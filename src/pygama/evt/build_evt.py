"""
This module implements routines to build the `evt` tier.
"""

from __future__ import annotations

import importlib
import itertools
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import awkward as ak
import h5py
import lh5
import numpy as np
from lgdo import Array, ArrayOfEqualSizedArrays, Table, VectorOfVectors

from ..utils import load_dict
from . import aggregators, utils
from .build_tcm import _concat_tables

log = logging.getLogger(__name__)


def build_evt(
    datainfo: utils.DataInfo | Mapping[str, Sequence[str, ...]],
    config: str | Mapping[str, ...],
    wo_mode: str = "write_safe",
    view_group: str | Sequence[str] | None = "ch*",
    buffer_len=10**4,
) -> Table | None:
    r"""Transform data from hit-structured tiers to event-structured data.

    Parameters
    ----------
    datainfo
        input and output LH5 datainfo with HDF5 groups where tables are found,
        (see :obj:`.utils.DataInfo`). Example: ::

            # syntax: {"tier-name": ("file-name", "hdf5-group"[, "table-format"])}
            {
              "tcm": ("data-tier_tcm.lh5", "hardware_tcm_1"),
              "dsp": ("data-tier_dsp.lh5", "dsp", "ch{}"),
              "hit": ("data-tier_hit.lh5", "hit", "ch{}"),
              "evt": ("data-tier_evt.lh5", "evt")
            }

    config
        name of configuration file or dictionary defining event fields. Channel
        lists can be defined by importing a metadata module.

        - ``channels`` specifies the channels used to for this field (either a
          string or a list of strings).
        - ``channel_mapping`` specifies a dictionary that maps the channel to a name
        - ``operations`` defines the event fields (``name=key``). If the key
          contains slahes it will be interpreted as the path to the output
          field inside nested sub-tables.
        - ``outputs`` defines the fields that are actually included in the
          output table.

        Inside the ``operations`` block:

        - ``aggregation_mode`` defines how the channels should be combined (see
          :func:`evaluate_expression`).
        - ``expression`` defines the expression or function call to apply
          (see :func:`evaluate_expression`),
        - ``query`` defines an expression to mask the aggregation.
        - ``parameters`` defines any other parameter used in expression.
        - ``dtype`` defines the NumPy data type of the resulting data.
        - ``initial`` defines the initial/default value. Useful with some types
          of aggregators.
        - ``lgdo_attrs`` defines LGDO attributes to attach to the output column.
          When ``expression`` references a single lower-tier field (e.g.
          ``hit.quality_flags``), any LGDO attributes stored on that source
          field (such as ``bit_names``) are automatically forwarded to the evt
          column. Attributes specified via ``lgdo_attrs`` take precedence over
          forwarded ones. Forwarding is skipped for ``function`` mode and for
          expressions that reference more than one field.

        For example:

        .. code-block:: json

            {
              "channels": {
                "geds_on": ["ch1084803", "ch1084804", "ch1121600"],
                "spms_on": ["ch1057600", "ch1059201", "ch1062405"],
                "muon": "ch1027202",
              },
              "channelmap" : {
                "ch1084803": "Gethin",
                "ch1084804": "Gertrude",
                "ch1121600": "Geoffrey",
                "ch1057600": "Simon",
                "ch1059201": "Sinbad",
                "ch1062405": "Silvia",
                "ch1027202": "Mulan"
                },
              "outputs": ["energy_id", "multiplicity"],
              "operations": {
                "energy_id":{
                  "channels": "geds_on",
                  "aggregation_mode": "gather",
                  "query": "hit.cuspEmax_ctc_cal > 25",
                  "expression": "tcm.table_key",
                  "sort": "ascend_by:dsp.tp_0_est"
                },
                "energy":{
                  "aggregation_mode": "keep_at_ch:evt.energy_id",
                  "expression": "hit.cuspEmax_ctc_cal > 25"
                }
                "is_muon_rejected":{
                  "channels": "muon",
                  "aggregation_mode": "any",
                  "expression": "dsp.wf_max > a",
                  "parameters": {"a": 15100},
                  "initial": false
                },
                "multiplicity":{
                  "channels":  ["geds_on", "geds_no_psd", "geds_ac"],
                  "aggregation_mode": "sum",
                  "expression": "hit.cuspEmax_ctc_cal > a",
                  "parameters": {"a": 25},
                  "initial": 0
                },
                "t0":{
                  "aggregation_mode": "keep_at_ch:evt.energy_id",
                  "expression": "dsp.tp_0_est",
                  "initial": "np.nan"
                },
                "lar_energy":{
                  "channels": "spms_on",
                  "aggregation_mode": "function",
                  "expression": "pygama.evt.modules.spms.gather_pulse_data(<...>, observable='hit.energy_in_pe')"
                },
              }
            }

    view_group
        wildcard expression for identifying channel views in TCM.
        For each, an evt channel view will be created of the event
        tier with an identical entry selection.

    wo_mode
        writing mode, see :func:`lh5.io.core.write`.
    """
    if not isinstance(config, dict):
        config = load_dict(config)

    if "channels" not in config:
        msg = "channel field needs to be specified in the config"
        raise ValueError(msg)
    if "operations" not in config:
        msg = "operations field needs to be specified in the config"
        raise ValueError(msg)

    # convert into a nice named tuple
    if not isinstance(datainfo, utils.DataInfo):
        datainfo = utils.make_files_config(datainfo)

    # check chname_fmt validity
    chname_fmt = datainfo.hit.table_fmt
    pattern_check = re.findall(r"{([^}]*?)}", chname_fmt)
    if len(pattern_check) != 1:
        msg = "chname_fmt must have exactly one placeholder {}"
        raise ValueError(msg)
    if "{" in pattern_check[0] or "}" in pattern_check[0]:
        msg = f"{chname_fmt=} has an invalid placeholder."
        raise ValueError(msg)
    hit_keys = [
        key
        for key in lh5.ls(datainfo.hit.file)
        if utils.get_tcm_id_by_pattern(chname_fmt, key) is not None
    ]
    if (
        utils.get_table_name_by_pattern(
            chname_fmt,
            utils.get_tcm_id_by_pattern(chname_fmt, hit_keys[0]),
        )
        != hit_keys[0]
    ):
        msg = f"chname_fmt {chname_fmt} does not match keys in data!"
        raise ValueError(msg)

    # create channel list according to config
    # This can be either read from the meta data
    # or a list of channel names
    log.debug("creating channel dictionary")

    channels = {}

    for key, v in config["channels"].items():
        if isinstance(v, dict):
            # it is a meta module. module_name must exist
            if "module" not in v:
                msg = "Need module_name to load channel via a meta data module"
                raise ValueError(msg)

            attr = {}
            # the time_key argument is mandatory
            if "time_key" not in v:
                msg = "the 'time_key' configuration field is mandatory"
                raise RuntimeError(msg)

            # if "None" do None
            if v["time_key"] == "None":
                attr["time_key"] = None

            # load module
            p, m = v["module"].rsplit(".", 1)
            met = getattr(importlib.import_module(p, package=__package__), m)
            channels[key] = met(v | attr)

        elif isinstance(v, str):
            channels[key] = [v]

        elif isinstance(v, list):
            channels[key] = list(v)

    if "channel_mapping" in config:
        channel_mapping = config["channel_mapping"]
        if isinstance(channel_mapping, str):
            channel_mapping = load_dict(channel_mapping)
    else:
        channel_mapping = None

    with lh5.LH5Store(keep_open=True) as store:
        # in append mode, check offset for writing views
        offset = 0
        try:
            if wo_mode in ("append", "a") and datainfo.evt.file is not None:
                offset = lh5.io.read_n_rows(datainfo.evt.group, datainfo.evt.file)
            if offset is None:
                offset = 0
        except lh5.io.exceptions.LH5DecodeError:
            pass

        evt_tbl = build_evt_cols(
            datainfo, config, channels, store, wo_mode, buffer_len, channel_mapping
        )

        # write channel views using same entry selections as views in TCM
        if datainfo.evt.file is not None and view_group is not None:
            if isinstance(view_group, str):
                view_group = [view_group]

            for vg in itertools.chain.from_iterable(
                [lh5.ls(datainfo.tcm.file, f"{vg}") for vg in view_group]
            ):
                view = store.gimme_file(datainfo.tcm.file)[vg].get(datainfo.tcm.group)
                datatype = view.attrs.get("datatype") if view is not None else None
                if not isinstance(datatype, str) or datatype[:4] != "view":
                    msg = f"{vg} does not contain a view called {datainfo.tcm.group}; skipping"
                    log.warning(msg)
                    continue

                # Just read the entries, and write an evt view with same ones
                entries = view["entries"][:] + offset
                lh5.write_view(
                    datainfo.evt.group,
                    entries,
                    f"{vg}/{datainfo.evt.group}",
                    datainfo.evt.file,
                    "hard",
                )

    if datainfo.evt.file is None:
        return evt_tbl
    return None


def build_evt_cols(
    datainfo: utils.DataInfo | Mapping[str, Sequence[str, ...]],
    config: dict,
    channels: list,
    store: lh5.LH5Store,
    wo_mode: str = "write_safe",
    buffer_len=10**4,
    channel_mapping: dict | None = None,
) -> Table | None:
    """
    Iterates through the TCM file and builds the event table according to the
    configuration file. The event table is written to the output file if an
    evt output file is specified otherwise it is returned.

    Parameters
    ----------
    datainfo
        input and output LH5 datainfo with HDF5 groups where tables are found,
        (see :obj:`.utils.DataInfo`). Example: ::

            # syntax: {"tier-name": ("file-name", "hdf5-group"[, "table-format"])}
            {
              "tcm": ("data-tier_tcm.lh5", "hardware_tcm_1"),
              "dsp": ("data-tier_dsp.lh5", "dsp", "ch{}"),
              "hit": ("data-tier_hit.lh5", "hit", "ch{}"),
              "evt": ("data-tier_evt.lh5", "evt")
            }

    config
        dict as defined in the :func:`build_evt` function.
    channels
        list of channels to be used in the event table.
    store
        LH5Store for handling file IO
    wo_mode
        writing mode, see :func:`lh5.io.core.write`.
    buffer_len
        number of rows to be processed at once.
    channel_mapping
        dictionary that maps the channel to a name. This can be used in functions
        to get the channel name instead of the channel number.

    Returns
    -------
    None
        if an evt output file is specified otherwise the event table is returned.
    """

    # convert into a nice named tuple
    if not isinstance(datainfo, utils.DataInfo):
        datainfo = utils.make_files_config(datainfo)

    if (
        datainfo.evt.file is not None
        and wo_mode == "of"
        and Path(datainfo.evt.file).exists()
    ):
        Path(datainfo.evt.file).unlink()

    # Take ownership of the input files for the whole run. Every lower-tier
    # read otherwise reopens the file, and there is one such read per
    # (chunk, operation, channel) -- hundreds of thousands of opens for a
    # calibration file. lh5.ls/lh5.read accept an open handle directly.
    datainfo = _open_input_tiers(datainfo, store)
    cache = utils.EvtCache()
    return _build_evt_cols(
        datainfo, config, channels, store, wo_mode, buffer_len, channel_mapping, cache
    )


def _open_input_tiers(datainfo, store):
    """Replace each per-channel input tier's path with an open HDF5 handle.

    `evt` is the output, and `tcm` is streamed by :class:`lh5.LH5Iterator`,
    which takes a path — both keep theirs.
    """
    opened = {}
    for name, tier in datainfo._asdict().items():
        if name in ("evt", "tcm") or tier.file is None:
            continue
        if isinstance(tier.file, h5py.Group):  # caller already opened it
            continue
        handle = store.gimme_file(tier.file)
        opened[name] = tier._replace(file=handle)
    return datainfo._replace(**opened) if opened else datainfo


def _build_evt_cols(
    datainfo,
    config,
    channels,
    store,
    wo_mode,
    buffer_len,
    channel_mapping,
    cache,
) -> Table | None:
    evt_tables = []

    # Pre-compute source attrs for single-field aggregation operations.
    # Done once here because attrs are file-level metadata, not per-chunk data.
    # Excluded: function mode (result is unrelated to the referenced field).
    lower_tiers = [k for k in datainfo._asdict() if k not in ("tcm", "evt")]
    all_channels = list(itertools.chain.from_iterable(channels.values()))
    op_source_attrs = {}
    for _op_field, _op_v in config["operations"].items():
        mode = _op_v.get("aggregation_mode", "")
        if not mode or mode == "function":
            continue
        expr_fields = re.findall(
            rf"({'|'.join(re.escape(t) for t in lower_tiers)})\.([a-zA-Z_$][\w$]*)",
            _op_v["expression"],
        )
        if len(expr_fields) == 1:
            _tier_name, _field_name = expr_fields[0]
            src_attrs = utils.get_lgdo_attrs(
                datainfo, all_channels, _tier_name, _field_name
            )
            if src_attrs:
                op_source_attrs[_op_field] = src_attrs

    for tcm_lh5 in lh5.LH5Iterator(
        datainfo.tcm.file,
        datainfo.tcm.group,
        buffer_len=buffer_len,
        field_mask=["table_key", "row_in_table"],
    ):
        # load tcm data from disk
        cache.new_chunk()
        tcm = utils.TCMData(
            table_key=tcm_lh5.table_key.view_as("ak"),
            row_in_table=tcm_lh5.row_in_table.view_as("ak"),
            cache=cache,
        )

        # get number of events in file (ask the TCM)
        table = Table(size=len(tcm_lh5))

        # now loop over operations (columns in evt table)
        for field, v in config["operations"].items():
            log.debug("processing field: '%s'", field)

            # if mode not defined in operation, it can only be an operation on the
            # evt level
            if "aggregation_mode" not in v:
                # compute and eventually get rid of evt. suffix
                obj = table.eval(
                    v["expression"].replace("evt.", ""), v.get("parameters", {})
                )

                # add attributes if present
                if "lgdo_attrs" in v:
                    obj.attrs |= v["lgdo_attrs"]

                if "description" in v:
                    obj.attrs["description"] = v["description"]

            # else we build the event entry
            else:
                if "channels" not in v:
                    channels_e = []
                elif isinstance(v["channels"], str):
                    channels_e = channels[v["channels"]]
                elif isinstance(v["channels"], list):
                    channels_e = list(
                        itertools.chain.from_iterable(
                            [channels[e] for e in v["channels"]]
                        )
                    )
                channels_skip = []
                if "exclude_channels" in v:
                    if isinstance(v["exclude_channels"], str):
                        channels_skip = channels[v["exclude_channels"]]
                    elif isinstance(v["exclude_channels"], list):
                        channels_skip = list(
                            itertools.chain.from_iterable(
                                [channels[e] for e in v["exclude_channels"]]
                            )
                        )

                defaultv = v.get("initial", np.nan)
                if isinstance(defaultv, str) and (
                    defaultv in ["np.nan", "np.inf", "-np.inf"]
                ):
                    defaultv = eval(defaultv)

                obj = evaluate_expression(
                    datainfo,
                    tcm,
                    channels=channels_e,
                    channels_skip=channels_skip,
                    mode=v["aggregation_mode"],
                    expr=v["expression"],
                    n_rows=len(tcm_lh5),
                    table=table,
                    parameters=v.get("parameters", None),
                    query=v.get("query", None),
                    default_value=defaultv,
                    sorter=v.get("sort", None),
                    channel_mapping=channel_mapping,
                )

                # forward attrs pre-computed from the source lower-tier field
                if field in op_source_attrs:
                    obj.attrs |= op_source_attrs[field]

                # add attribute if present (user attrs override source attrs)
                if "lgdo_attrs" in v:
                    obj.attrs |= v["lgdo_attrs"]

                if "description" in v:
                    obj.attrs["description"] = v["description"]

            # cast to type, if required
            # hijack the poor LGDO
            if "dtype" in v:
                type_ = v["dtype"]

                if isinstance(obj, Array):
                    obj.nda = obj.nda.astype(type_)
                if isinstance(obj, VectorOfVectors):
                    fldata_ptr = obj.flattened_data
                    while isinstance(fldata_ptr, VectorOfVectors):
                        fldata_ptr = fldata_ptr.flattened_data

                    fldata_ptr.nda = fldata_ptr.nda.astype(type_)

            log.debug("new column %s = %r", field, obj)
            table.add_field(field, obj)

        # might need to re-organize fields in subtables, create a new object for that
        nested_tbl = Table(size=len(tcm_lh5))
        output_fields = config.get("outputs", table.keys())

        for field, obj in table.items():
            # also only add fields requested by the user
            if field not in output_fields:
                continue

            # if names contain slahes, put in sub-tables
            lvl_ptr = nested_tbl
            subfields = field.strip("/").split("___")
            for level in subfields:
                # if we are at the end, just add the field
                if level == subfields[-1]:
                    lvl_ptr.add_field(level, obj)
                    break

                if not level:
                    msg = f"invalid field name '{field}'"
                    raise RuntimeError(msg)

                # otherwise, increase nesting
                if level not in lvl_ptr:
                    lvl_ptr.add_field(level, Table(size=len(tcm_lh5)))
                lvl_ptr = lvl_ptr[level]

        # write output fields into outfile
        if output_fields:
            if datainfo.evt.file is None:
                evt_tables.append(nested_tbl)
            else:
                store.write(
                    obj=nested_tbl,
                    name=datainfo.evt.group,
                    lh5_file=datainfo.evt.file,
                    wo_mode="o" if wo_mode == "u" else "a",
                )
        else:
            # warning will be given on each iteration, maybe not ideal?
            log.warning("no output fields specified, no file will be written.")
            evt_tables.append(nested_tbl)
    if datainfo.evt.file is None:
        return _concat_tables(evt_tables)
    return None


def evaluate_expression(
    datainfo: utils.DataInfo | Mapping[str, Sequence[str, ...]],
    tcm: utils.TCMData,
    channels: Sequence[str],
    channels_skip: Sequence[list],
    mode: str,
    expr: str,
    n_rows: int,
    table: Table = None,
    parameters: Mapping[str, Any] | None = None,
    query: str | None = None,
    default_value: bool | float = np.nan,
    sorter: str | None = None,
    channel_mapping: dict | None = None,
) -> Array | ArrayOfEqualSizedArrays | VectorOfVectors:
    """Evaluates the expression defined by the user across all channels
    according to the mode.

    Parameters
    ----------
    datainfo
        input and output LH5 files with HDF5 groups where tables are found.
        (see :obj:`.utils.DataInfo`)
    tcm
        tcm data structure (see :obj:`.utils.TCMData`)
    channels
       list of channel names across which expression gets evaluated
    channels_skip
       list of channels which get set to default value during evaluation. In
       function mode they are removed entirely
    mode
       The mode determines how the event entry is calculated across channels.
       Options are:

       - ``first_at:sorter``: aggregates across channels by returning the
         expression of the channel with smallest value of sorter.
       - ``last_at``: aggregates across channels by returning the expression of
         the channel with largest value of sorter.
       - ``sum``: aggregates by summation.
       - ``any``: aggregates by logical or.
       - ``all``: aggregates by logical and.
       - ``keep_at_ch:ch_field``: aggregates according to passed ch_field.
       - ``keep_at_idx:tcm_idx_field``: aggregates according to passed tcm
         index field.
       - ``gather``: channels are not combined, but result saved as
         :class:`.VectorOfVectors`, with the channels of each event in TCM
         order (unless `sorter` is given).
       - ``function``: the function call specified in `expr` is evaluated, and
         the resulting column is inserted into the output table.

    query
       a query that can mask the aggregation.
    expr
       the expression. That can be any mathematical equation/comparison. If
       `mode` is ``function``, the expression needs to be a special processing
       function defined in :mod:`.modules`. In the expression, parameters from
       either `evt` or lower tiers (from operations performed before this one!
       Dictionary operations order matters), or from the ``parameters`` field
       can be used. Fields can be prefixed with the tier id (e.g.
       ``evt.energy`` or `hit.quality_flag``).
    n_rows
       number of rows to be processed.
    table
       table of `evt` tier data.
    parameters
       dictionary of parameters defined in the ``parameters`` field in the
       configuration dictionary.
    default_value
       default value of evaluation.
    sorter
       can be used to sort vector outputs according to sorter expression (see
       :func:`.evaluate_to_vector`).
    channel_mapping
       dictionary that maps the channel to a name. This can be used in functions
       to get the channel name instead of the channel number.

    Note
    ----
    The specification of custom functions that can be used as expression is
    documented in :mod:`.modules`.
    """
    if not isinstance(datainfo, utils.DataInfo):
        datainfo = utils.make_files_config(datainfo)

    # build dictionary of parameter names and their values
    # a parameter can be a column in the existing table...
    pars_dict = {}

    if table is not None:
        pars_dict = {
            k: v for k, v in table.items() if isinstance(v, Array | VectorOfVectors)
        }

    # ...or defined through the configuration
    if parameters:
        pars_dict = pars_dict | parameters

    if mode == "function":
        # syntax:
        #
        #     pygama.evt.modules.spms.my_func([...], arg1=val, arg2=val)

        # get arguments list passed to the function (outermost parentheses)
        result = re.search(r"\((.*)\)$", expr.strip(), re.DOTALL)
        if result is None:
            msg = f"could not parse the function arguments in '{expr}'"
            raise RuntimeError(msg)

        args_str = result.group(1)

        # handle tier scoping: evt.<>
        args_str = args_str.replace("evt.", "")

        good_chns = [x for x in channels if x not in channels_skip]

        # replace stuff before first comma with list of mandatory args
        full_args_str = "datainfo, tcm, table_names, channel_mapping," + ",".join(
            args_str.split(",")[1:]
        )

        # get module and function names
        func_call = expr.strip().split("(")[0]
        subpackage, _ = func_call.rsplit(".", 1)
        package = subpackage.split(".")[0]

        # import function into current namespace
        log.debug("importing module %s", subpackage)
        importlib.import_module(subpackage, package=__package__)

        # declare imported package as globals (see eval() call later)
        globs = {
            package: importlib.import_module(package),
        }

        # lookup dictionary for variables used in function arguments (see eval() call later)
        locs = {
            "datainfo": datainfo,
            "tcm": tcm,
            "table_names": good_chns,
            "channel_mapping": channel_mapping,
        } | pars_dict

        # evil eval() to avoid annoying args casting logic
        call_str = f"{func_call}({full_args_str})"
        log.debug("evaluating %s", call_str)
        log.debug("...globals=%s", globs)
        log.debug("...locals=%s", locs)

        return eval(call_str, globs, locs)

    # find parameters in evt file or in parameters
    field_list = re.findall(
        rf"({'|'.join(datainfo._asdict().keys())}).([a-zA-Z_$][\w$]*)", expr
    )

    # check if query is either on channel basis or evt basis (and not a mix)
    query_mask = query
    if query is not None:
        hit_tiers = [k for k in datainfo._asdict() if k != "evt"]
        if "evt." in query and (any(t in query for t in hit_tiers)):
            msg = f"Query can't be a mix of {datainfo.evt.group} tier and lower tiers."
            raise ValueError(msg)

        # if it is an evt query we can evaluate it directly here
        if table and "evt." in query:
            query_mask = eval(query.replace("evt.", ""), dict(table))

    # switch through modes
    if table and (mode.startswith(("keep_at_ch:", "keep_at_idx:"))):
        if mode.startswith("keep_at_ch:"):
            ch_comp = table[mode[11:].replace("evt.", "")]
        else:
            ch_comp = table[mode[12:].replace("evt.", "")]
            if isinstance(ch_comp, Array):
                ch_comp = Array(
                    ak.flatten(tcm.table_key)[ch_comp.view_as("np")].to_numpy()
                )
            elif isinstance(ch_comp, VectorOfVectors):
                ch_comp = ch_comp.view_as("ak")
                ch_comp = VectorOfVectors(
                    ak.unflatten(
                        ak.flatten(tcm.table_key)[ak.flatten(ch_comp)].to_numpy(),
                        ak.count(ch_comp, axis=-1),
                    )
                )
            else:
                raise NotImplementedError(
                    type(ch_comp)
                    + " not supported (only Array and VectorOfVectors are supported)"
                )

        if isinstance(ch_comp, Array):
            return aggregators.evaluate_at_channel(
                datainfo=datainfo,
                tcm=tcm,
                channels=channels,
                channels_skip=channels_skip,
                expr=expr,
                field_list=field_list,
                ch_comp=ch_comp,
                pars_dict=pars_dict,
                default_value=default_value,
                channel_mapping=channel_mapping,
            )

        if isinstance(ch_comp, VectorOfVectors):
            return aggregators.evaluate_at_channel_vov(
                datainfo=datainfo,
                tcm=tcm,
                expr=expr,
                field_list=field_list,
                ch_comp=ch_comp,
                channels=channels,
                channels_skip=channels_skip,
                pars_dict=pars_dict,
                default_value=default_value,
                channel_mapping=channel_mapping,
            )

        msg = (
            f"{type(ch_comp).__name__} not supported "
            "(only Array and VectorOfVectors are supported)"
        )
        raise NotImplementedError(msg)

    if "first_at:" in mode or "last_at:" in mode:
        sorter = tuple(
            re.findall(
                rf"({'|'.join(datainfo._asdict().keys())}).([a-zA-Z_$][\w$]*)",
                mode.rsplit("first_at:", maxsplit=1)[-1],
            )[0]
        )
        return aggregators.evaluate_to_first_or_last(
            datainfo=datainfo,
            tcm=tcm,
            channels=channels,
            channels_skip=channels_skip,
            expr=expr,
            field_list=field_list,
            query=query_mask,
            n_rows=n_rows,
            sorter=sorter,
            pars_dict=pars_dict,
            default_value=default_value,
            is_first="first_at:" in mode,
            channel_mapping=channel_mapping,
        )

    if mode in ["sum", "any", "all"]:
        return aggregators.evaluate_to_scalar(
            datainfo=datainfo,
            tcm=tcm,
            mode=mode,
            channels=channels,
            channels_skip=channels_skip,
            expr=expr,
            field_list=field_list,
            query=query_mask,
            n_rows=n_rows,
            pars_dict=pars_dict,
            default_value=default_value,
            channel_mapping=channel_mapping,
        )
    if mode == "gather":
        return aggregators.evaluate_to_vector(
            datainfo=datainfo,
            tcm=tcm,
            channels=channels,
            channels_skip=channels_skip,
            expr=expr,
            field_list=field_list,
            query=query_mask,
            n_rows=n_rows,
            pars_dict=pars_dict,
            default_value=default_value,
            sorter=sorter,
            channel_mapping=channel_mapping,
        )

    msg = f"'{mode}' is not a valid mode"
    raise ValueError(msg)
