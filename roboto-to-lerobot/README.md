# roboto-to-lerobot

Convert data ingested into the Roboto Data Platform into a LeRobot dataset.


The action is driven by a **Roboto Collection of events or of sessions**:
each event or session in the input collection becomes one episode in a single
combined LeRobot dataset, and the events on a session become that episode's
sub-tasks (see [Session collections and sub-tasks](#session-collections-and-sub-tasks)).
The signal/topic schema, alignment strategy, and any pre/post transforms are
described in a contract YAML that the action reads from the org's assets — see
[CONTRACT.md](CONTRACT.md) for the full schema reference, or
[`contract_demo_reassemble.yaml`](example_notebook/contract_demo_reassemble.yaml) for a worked
example. The action needs no input dataset: it exports into the invocation's
upload destination, or else into a new dataset (see [Output](#output)).

> **Breaking changes.** The contract is now read from the org's assets, and
> `contract` is a required parameter naming its path there, such as
> `lerobot-contracts/my_robot.yaml`. The action no longer reads a contract
> from the invocation dataset, and no longer finds a `contract.yaml` there by
> itself. It also no longer uploads to the invocation dataset when the
> invocation has no upload destination: such an export now fills a new
> dataset. To keep exporting into an existing dataset, set that dataset as
> the invocation's upload destination (`--output-dataset-id`).
>
> The `subtask_events` parameter was removed. Set
> [`labels.subtasks.events`](CONTRACT.md#labelssubtasks) in the contract to
> the same value, and remove the parameter from invocations and triggers:
> an export that still receives it fails before it converts anything.
>
> `stage: pre` low-pass filters are now designed for the topic's mean rate in
> the episode. They were designed for its median time step, which is too short
> for a topic whose messages are logged in pairs or bursts, so the filter cut
> far below its `cutoff_hz`. If a contract has a `stage: pre`
> `butterworth_lowpass`, or a `butterworth_lowpass_causal` without `fs_hz`, and
> no `resample_uniform` before it, convert again any dataset made from such a
> topic. Do not merge its old episodes with new ones. More things change:
>
> - A filter without `fs_hz` refuses a topic that pauses or changes its rate,
>   and the whole export then fails with an `UnsteadyRateError` that names the
>   event and the stream. A contract that converted such a topic before can
>   therefore fail now, until you apply one of
>   [the remedies](CONTRACT.md#built-in-transforms).
> - `butterworth_lowpass` now uses `fs_hz`, which it ignored before.
> - After a dropout too short to be refused, a topic's mean rate is below the
>   sensor's rate, and the filter's real cutoff is above `cutoff_hz` by the same
>   share. Setting `fs_hz` to the rate the sensor samples at corrects this. If a
>   topic instead loses single messages throughout, leave `fs_hz` out: the mean
>   rate is then the right one, and the sensor's rate would put the cutoff too
>   low.
> - `resample_uniform` returns as many samples as the topic has messages, so
>   the values of streams that use it change: slightly when the signal is
>   smooth, and more when it is noisy and its message times jitter, because a
>   frame can then take a neighbouring message.

The Roboto docs also cover this action:
[Convert Robot Data to a LeRobot Dataset](https://docs.roboto.ai/user-guides/convert-to-lerobot.html)
walks through a conversion end to end from the web UI, and
[Roboto to LeRobot Contract](https://docs.roboto.ai/reference/roboto-to-lerobot-contract.html)
is the published contract schema reference.

The contract format and the ROS message decoders are adapted from Isaac
Blankenau's [Rosetta](https://github.com/iblnkn/rosetta) project (Apache-2.0;
see [`LICENSE-rosetta`](src/roboto_to_lerobot/runtime/LICENSE-rosetta)).

Two action variants are deployed from the same source tree, one per LeRobot
dataset format:

| Action name              | LeRobot package | LeRobot dataset format |
|--------------------------|-----------------|------------------------|
| `roboto-to-lerobot-v2_1`   | `lerobot==0.3.x` | 2.1                    |
| `roboto-to-lerobot-v3_0`   | `lerobot==0.7.x` | 3.0                    |

There is one `src/` tree. The variants differ only by the lerobot version
baked into the image at build time, via the `LEROBOT_VERSION` build arg — so
**the image decides which variant runs, not the parameters**. Pick one by
action name when invoking on hosted compute, or with
`scripts/invoke_local.sh --variant` when running locally; the
version-to-variant mapping lives in [`scripts/variants.sh`](scripts/variants.sh).

## Table of Contents

- [Quick Start](#quick-start)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Parameters](#parameters)
  - [Running](#running)
    - [Local Invocation](#local-invocation)
    - [Hosted Invocation](#hosted-invocation)
- [Output](#output)
- [Session collections and sub-tasks](#session-collections-and-sub-tasks)
- [Lineage](#lineage)
- [Lance output](#lance-output)
- [LeRobot 0.7 in roboto-to-lerobot-v3_0](#lerobot-07-in-roboto-to-lerobot-v3_0)
- [Authoring a contract](#authoring-a-contract)
- [Development](#development)
- [Deployment](#deployment)

## Quick Start

### Prerequisites

- **Docker** (Engine 19.03+): Local invocation always runs in Docker for production parity
- **Python 3**: A supported version (see [.python-version](.python-version))

```bash
$ docker --version
$ python3 --version
```

### Installation

Set up a virtual environment and install dependencies with the following command:

```bash
$ ./scripts/setup.sh
```

You must be setup to [access Roboto programmatically](https://docs.roboto.ai/getting-started/programmatic-access.html). Verify with the following command:
```bash
$ .venv/bin/roboto users whoami
```

### Parameters

| Name            | Required | Default | Description                                                                                                                                                            |
|-----------------|----------|---------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `collection_id` | yes      | —       | ID of a Roboto Collection whose `resource_type` is `event` or `session`. Each event or session in the collection becomes one episode in the output dataset. A session's window is its aggregate time bounds; a session without bounds falls back to the windows it holds of its files, or to the span of the contract topics on them. Sessions that re-anchor a file with a `unix_epoch_offset_ns` are rejected. The collection's version observed at invocation time is recorded in the output manifest for reproducibility. For session collections, each `episode_to_event` / `skipped_events` entry in the manifest carries `session_id` and `source_dataset_ids`, with `event_id` set to `null`. |
| `contract`      | yes      | —       | Path of the contract YAML in the org's assets, such as `lerobot-contracts/my_robot.yaml`. Describes the topics, alignment, and transforms used to build each episode. See [CONTRACT.md](CONTRACT.md) for the full schema, or [`contract_demo_reassemble.yaml`](example_notebook/contract_demo_reassemble.yaml) for a worked example. The run fails before converting if no file is at that path. Every export archives the contract's bytes and records its path and sha256. |
| `new_dataset_name` | no    | `LeRobot export of <collection name>` | Name of the new dataset the export fills when the invocation has no upload destination, at most 120 characters. Every export creates its own dataset, even when another dataset has the same name. Setting it to an empty or blank value, or together with an upload destination, fails the run before converting. See [Output](#output). |
| `output_tags`   | no       | `lerobot,derived` | Comma-separated tags for the output dataset, applied once the converted files are uploaded, so a `dataset.tag_added` trigger sees the whole dataset. `lerobot` marks a dataset that holds a LeRobot dataset, and `derived` one produced from other data in Roboto rather than a source recording. A value replaces the default rather than adding to it; set it empty (`--parameter output_tags=`) to apply no tags. A tag the dataset already has is removed and added again so its trigger fires. Check which triggers in your org fire on a tag before using it. |
| `output_custom_fields` | no | — | Comma-separated `name=value` pairs to set as custom fields of the output dataset, applied with `output_tags` once the converted files are uploaded, for example `robot=arm_v2,site=lab_a`. Each entry splits at its first `=`, and whitespace around names and values is dropped, so a value may contain `=` but not a comma; an entry without a name or a value fails the run before converting. Values are sent as text, so they suit String, Enum and Timestamp fields. A field your org has not defined for datasets, or a value it rejects, is logged as a warning, which the default log level hides (pass `--log-level warning` or `info`), and the export still succeeds. |
| `pool_size`     | no       | auto-sized | Worker processes that read and process events in parallel, per shard. Left unset it auto-sizes to `min(16, cpu_count / shard_count)` — on the default 16-vCPU compute with `shard_count=3` that is `5`. Any explicit value is used verbatim and is not capped. |
| `encoder_threads` | no     | `2` (built in) | Level of parallelism given to the SVT-AV1 video encoder, per camera stream. Higher values encode each camera faster. The export waits for the encoder rather than dropping frames, so a low value costs time, not frames. Left unset it uses the built-in `2`. Only `roboto-to-lerobot-v3_0` acts on it; `roboto-to-lerobot-v2_1` (lerobot 0.3.3) accepts it and silently ignores it, having no equivalent knob. |
| `video_crf` | no | `30` (lerobot default) | Video quality for every camera, as the SVT-AV1 constant rate factor: an integer from 1 to 63. Lower values keep more detail and make larger files. Only `roboto-to-lerobot-v3_0` accepts it; `roboto-to-lerobot-v2_1` fails the run if it is set. |
| `video_preset` | no | `12` (lerobot default) | SVT-AV1 speed preset for every camera: an integer from 0 to 13. Lower values compress better but encode much more slowly, which lengthens the run. Only `roboto-to-lerobot-v3_0` accepts it. |
| `video_gop` | no | `2` (lerobot default) | Keyframe interval for every camera, in frames: an integer of 1 or more. Larger values make much smaller files, and reading one frame at random takes longer because decoding starts at the keyframe before it; every frame still decodes exactly. Only `roboto-to-lerobot-v3_0` accepts it. |
| `shard_count`   | no       | `3`     | Parallel writer shards. Each shard writes a partial dataset independently, and the shards are then merged by stream-copy with no re-encoding. Sharded writing needs `lerobot.datasets.aggregate.aggregate_datasets`, which lerobot 0.3.x lacks, so without the episode cache only `roboto-to-lerobot-v3_0` acts on it: `roboto-to-lerobot-v2_1` accepts it and ignores it, falling back to a single writer and logging a warning. With `episode_cache=true`, both variants use it as the maximum number of processes that convert the episodes missing from the cache. Without the episode cache, sharding also groups the merged dataset's episodes by shard rather than strictly chronologically; each episode's original `start_time_ns` is preserved in the output manifest. |
| `episode_cache` | no | `false` | Set to `true` to cache each converted episode in the org's assets, so a re-export converts only new or changed events or sessions. Each episode is stored once, as a one-episode LeRobot dataset at `.lerobot-cache/<recipe_hash>/<episode_key>/`, a hidden folder in the org's assets. The recipe hash covers the contract, the converter source, the lerobot version, the output features, the robot type the export writes (see [Output](#output)) and the video encoder settings, so changing `video_crf`, `video_preset` or `video_gop` converts every episode again. The episode key covers the event or session (id, bounds, task, and the source dataset of an event) and the source topics it reads, so an edited event, a session whose bounds or files changed, or a re-uploaded file is converted again. At most `shard_count` processes convert the episodes missing from the cache, and each new entry is uploaded as soon as it is converted. The export then merges cached and new episodes in chronological order without re-encoding: `roboto-to-lerobot-v3_0` stream-copies them into its packed files, and `roboto-to-lerobot-v2_1` moves each episode's files into place and renumbers the episode. The dataset's [lineage](#lineage) records which episodes came from the cache. Both variants act on it, each caching episodes in its own LeRobot format. |
| `output_format` | no | `lerobot` | `lerobot` writes the LeRobot dataset; `lance` writes its [Lance layout](#lance-output) to `lance/` instead; `both` writes both. See [Output](#output) for where each goes. Only `roboto-to-lerobot-v3_0` supports `lance` and `both`; `roboto-to-lerobot-v2_1` fails the run before converting. |

### Running

Upload the contract YAML to your org's assets first, for example with the
Python SDK:

```python
import pathlib
from roboto.domain.orgs import Org

Org.from_id("<ORG_ID>").assets.upload_file(
    pathlib.Path("my_robot.yaml"), "lerobot-contracts/my_robot.yaml",
)
```

#### Local Invocation

> **Note:** For complete local invocation documentation and examples, see [DEVELOPING.md](DEVELOPING.md#invoking-locally).

Use `scripts/invoke_local.sh` and name the variant you want. It builds that
variant and runs it through `roboto actions invoke-local`:

```bash
$ ./scripts/invoke_local.sh --variant v2_1 \
    --parameter collection_id="<COLLECTION_ID>" \
    --parameter contract="lerobot-contracts/my_robot.yaml" \
    --dry-run
```

`--variant` takes `v2_1` or `v3_0` (default `v3_0`); every other argument is
forwarded to the CLI unchanged. Add `--skip-build` to re-run against an
already-built variant image and skip the image rebuild.

The wrapper exists because the variant is decided by the lerobot version baked
into the image at build time, and `roboto actions invoke-local <dir>` always
rebuilds the directory with a plain `docker build`, with no way to pass
`--build-arg`. Run directly it can therefore only ever produce the Dockerfile's
default pin — the `v3_0` variant:

```bash
# Equivalent to --variant v3_0. Cannot be made to run v2_1.
$ .venv/bin/roboto --log-level=info actions invoke-local \
    --parameter collection_id="<COLLECTION_ID>" \
    --parameter contract="lerobot-contracts/my_robot.yaml" \
    --dry-run
```

A local run has no upload destination, so without `--dry-run` it creates a
new dataset in your org and uploads the export to it. With `--dry-run` it
creates nothing and leaves the export in the local workspace's output folder.

Full usage:
```bash
$ .venv/bin/roboto actions invoke-local --help
```

#### Hosted Invocation

> **Note:** To run this action on Roboto's hosted compute, you must first build and deploy it. See relevant section in [DEVELOPING.md](DEVELOPING.md#build-and-deployment) for more.

The action name selects the variant — that is the only thing that does.
`roboto actions invoke` passes its own log level to the action, and the
default (`ERROR`) hides the action's info and warning lines, including the
id of the new dataset and the warning for a custom field that was not set. Pass
`--log-level info` to see them. Export into a new dataset:
```bash
$ .venv/bin/roboto --log-level info actions invoke \
    --parameter collection_id="<COLLECTION_ID>" \
    --parameter contract="lerobot-contracts/my_robot.yaml" \
    --parameter new_dataset_name="My robot, pick and place" \
    roboto-to-lerobot-v3_0
```

Or export into an existing dataset, under a folder named after the invocation:
```bash
$ .venv/bin/roboto --log-level info actions invoke \
    --output-dataset-id=<DATASET_ID> \
    --parameter collection_id="<COLLECTION_ID>" \
    --parameter contract="lerobot-contracts/my_robot.yaml" \
    roboto-to-lerobot-v3_0
```


Full usage:
```bash
$ .venv/bin/roboto actions invoke --help
```

## Output

The export goes to the invocation's upload destination when it has one,
and otherwise to a new dataset:

| Upload destination | `new_dataset_name` | The export goes to |
|--------------------|--------------------|--------------------|
| not set | not set | a new dataset named `LeRobot export of <collection name>` (cut to 120 characters) |
| not set | set | a new dataset with that name |
| set | not set | that dataset, under `<invocation id>/` |
| set | set | nowhere: the run fails before converting, naming both settings |

An upload destination that is not a dataset counts as not set, as it does
for the runtime, which uploads only to a dataset. A `new_dataset_name` that
is longer than 120 characters, or set but empty or blank, fails the run
before converting.

**New dataset.** The action creates the dataset only once the conversion has
succeeded, so a failed run leaves no dataset behind, and uploads the export
to it itself. It logs the new dataset's id and name, which the default log
level hides (pass `--log-level info`); otherwise, find the dataset by
searching datasets for `metadata.lerobot.export.invocation_id` equal to the
invocation's id. The LeRobot dataset is at the top of the new dataset, so it
loads from a download of the whole dataset:

```
meta/  data/  videos/      the LeRobot dataset ("lerobot" or "both")
lance/                     its Lance layout ("lance" or "both", v3_0 only)
roboto/manifest.json       maps each episode to its event or session
roboto/contract.yaml       the contract's bytes, as the export read them
```

The new dataset's metadata holds one `lerobot` object. Its `export` records
the export: `invocation_id`, `collection_id`, `collection_version`,
`collection_resource_type`, `contract_name`, `contract_version`,
`contract_sha256`, `contract_path` (the contract's path in the org's
assets), `lerobot_version`, `total_episodes`, `total_frames`,
`task_fallback_count` (the number of episodes labelled with the contract's
fallback label; see [Labels](CONTRACT.md#labels)), `robot_type`,
`had_dedup` and `dedup_groups` (whether, and in how many groups, duplicate
copies of a topic were dropped; see `dedup` in the manifest), and `status`.
Its `repo_id` is the LeRobot repo id:
`roboto/<the dataset's name, lowercased, with each run of other characters
than letters and digits replaced by a hyphen>-<dataset id>`, so its last
segment differs between exports. `status` is `uploading` from the moment
the dataset is created and becomes `complete` once every file is uploaded
and the labels are applied: a dataset left at `uploading` holds an
interrupted export. The action leaves the invocation's output folder empty,
so the runtime uploads nothing anywhere else.

**Existing dataset.** The export goes under `<invocation id>/`, so repeated
exports into one dataset keep their own folders:

```
<invocation id>/combined/        the LeRobot dataset ("lerobot" or "both")
<invocation id>/lance/           its Lance layout ("lance" or "both", v3_0 only)
<invocation id>/manifest.json
<invocation id>/contract.yaml
```

The dataset's metadata gets an entry under `invocations.<invocation id>`
with the same keys as a new dataset's `lerobot.export` but `invocation_id`,
which is the entry's name, and `status`. Every file of the export gets
`invocation_id`, `contract_name`, `contract_version`, `contract_sha256`,
`contract_path`, `collection_id`, `collection_version`,
`collection_resource_type` and `lerobot_version` in its own metadata. The
`<invocation id>/combined/meta/info.json` file's metadata also gets a
`lerobot` object whose `repo_id` is `<dataset id>/<invocation id>`. The
dataset gets no `status`. With tags or custom fields to apply, which the
default `output_tags` gives, the action uploads the export itself first,
then labels the dataset; with neither (`output_tags` set empty and no
`output_custom_fields`), the runtime uploads the export after the action
exits.

**Labels.** `output_tags` and `output_custom_fields` are applied to the
output dataset, in either case, once every file of the export is in it.
Unless `output_tags` says otherwise, the dataset is tagged `lerobot` (it
holds a LeRobot dataset) and `derived` (it was produced from other data in
Roboto, not recorded). A
custom field that is not set logs a warning, which the default log level
hides (pass `--log-level warning` or `info`).

**Robot type.** The `robot_type` in `meta/info.json` comes from Roboto
when Roboto knows it: when every episode comes from a session with exactly
one device, and all those devices have the same device type, it is that
device type's name. Otherwise it is the contract's `robot_type`, or
`unknown` when the contract sets none. An event's episode never has a
device type, since a dataset event belongs to no session. A session's
devices or device type that cannot be looked up count as none, and the run
logs one warning for all of them. When device types differ, or only some
episodes have one, the run logs a warning naming the types found.

**Dry run.** A dry run (`--dry-run`) creates no dataset, uploads nothing,
applies no labels, and changes nothing on an upload destination; the export
stays in the invocation's output folder.

## Session collections and sub-tasks

An event episode covers the event's time window, read from the event's first
associated dataset. A session episode covers the session's time window, read
from the session's own files only, which may span several datasets.

Events on a session become that episode's **sub-tasks**, named after the
event, in the `language_persistent` column that lerobot 0.6 and later read.
The session's own events are used, or, in an org without session events, the
events on its files. Every event is used unless the contract's
[`labels.subtasks.events`](CONTRACT.md#labelssubtasks) narrows them by name
or tag. Frames no event covers get the sub-task `no_subtask`,
and `manifest.json` records every segment under `subtasks`. An episode leaves
out the frames for which a stream has no data and numbers the rest without
them. Its `episode_to_event` entry in the manifest lists the left-out frames
under `dropped_frames`, each as its position before the drop: position `i`
is the frame `i / fps` seconds after `start_time_ns`. Sub-tasks stay on the
frames their events cover. Datasets whose sessions have no events that
`labels.subtasks.events` selects are unchanged. Only `roboto-to-lerobot-v3_0` writes
sub-tasks: lerobot 0.3.3 has no column for them, so `roboto-to-lerobot-v2_1`
logs a warning and writes none.

Session episodes go through the rest of the export as event episodes do:

- **Episode cache.** A session's episode is cached under the session's id,
  bounds, task and the topics of its files. Sub-tasks are not part of a
  cache entry: the export writes them after it has merged cached and new
  episodes. Adding, renaming or moving an event on a session therefore
  changes the sub-tasks of the next export without converting the session
  again.
- **Lineage.** The [lineage](#lineage) names each episode's session in
  `session_id` and leaves `event_id` empty.
- **Lance output.** The [Lance layout](#lance-output) keeps the sub-task
  columns.

## Lineage

Every export records where its episodes came from inside the LeRobot
dataset's `meta/` folder, which travels with the dataset when you copy it or
convert it to Lance:

- `meta/roboto_lineage.json` (both variants) names the invocation, the
  collection and its version, the contract (name, version, sha256), the
  lerobot version, the recipe hash, the `robot_type` and its
  `robot_type_source` (`device_type`, `contract` or `unknown`; see
  **Robot type** under [Output](#output)), the `task_fallback_count`, and
  lists each episode's event id or session id (the other is null), source
  dataset id, start and end time in nanoseconds, and whether it came from
  the episode cache (with its `episode_key` when the cache was on).
- In a `roboto-to-lerobot-v3_0` dataset, the episode metadata also has the
  columns `roboto/event_id`, `roboto/session_id`, `roboto/source_dataset_id`,
  `roboto/start_time_ns`, `roboto/end_time_ns`, `roboto/cache_hit` and
  `roboto/recipe_hash`, so LeRobot can select episodes by their source:

  ```python
  from lerobot.datasets.lerobot_dataset import LeRobotDataset

  ds = LeRobotDataset(
      "my-export", root="<local copy of the LeRobot dataset>",
      episode_filter=lambda ep: ep["roboto/source_dataset_id"] == "<DATASET_ID>",
  )
  ```

  The columns survive LeRobot 0.7's `aggregate_datasets` and the Lance
  converter; `meta/roboto_lineage.json` survives only the Lance converter.
  LeRobot's `delete_episodes` and `split_dataset` keep neither.

The export's `manifest.json` (see [Output](#output) for where it goes)
maps each episode to its event or session, and records the same
`robot_type` and `robot_type_source`. Its `contract.path` is the contract's
path in the org's assets, and its `source_datasets` are the datasets the
episodes' data was read from. Neither file names the dataset the export is
in: a new dataset does not exist yet when they are written. Each file's
record in Roboto names its dataset, and the invocation id finds it from a
copy: a new dataset has it in `metadata.lerobot.export.invocation_id`, an
existing one under `metadata.invocations.<invocation id>`.

## Lance output

With `output_format=lance` or `both`, `roboto-to-lerobot-v3_0` writes the
dataset in LeRobot's Lance storage format to `lance/`, instead of or next to
the LeRobot dataset (see [Output](#output) for where each goes).
After the LeRobot dataset is built (with or without the episode cache), the
action converts it with the converter from the
[`lerobot-lancedb`](https://github.com/lancedb/lerobot-lancedb) package,
which LeRobot's `lancedb-convert` extra installs (its command-line form is
`lerobot-lance-convert`). The converter copies `meta/` (with the
[lineage](#lineage)), stores the frames in one Lance table and the bytes of
every video file, unchanged, in another, so the Lance layout is about the
size of the LeRobot dataset. It converts the whole dataset on every export,
even when the episode cache supplied every episode.

- **Reading.** Reading the Lance layout needs LeRobot >= 0.7.0, with
  torchcodec for the videos:
  `LeRobotDataset("<name>", root="<local path or fsspec URI such as s3://...>")`
  picks the Lance reader from `meta/info.json` (`"storage_format": "lance"`).
- **Training from object storage.** A training job can read the Lance layout in
  place from object storage with random access (a global shuffle) instead of
  downloading it first. The Lance reader lists the dataset's files, which the
  read-only credentials Roboto issues for a dataset do not allow, so it
  cannot read the copy in Roboto in place: download `lance/`, or copy it to a
  bucket you control, and read it from there.
- **Read-only.** LeRobot's `push_to_hub`, `aggregate_datasets` and dataset
  editing tools work only on the LeRobot dataset, so keep it (`both`) if you
  need them.

## LeRobot 0.7 in roboto-to-lerobot-v3_0

`roboto-to-lerobot-v3_0` writes its datasets with `lerobot==0.7.0`; it wrote
them with 0.6.1 before. The dataset format is still LeRobot 3.0, so datasets
from either version load in both.

- **The episode cache fills again once.** The recipe hash covers the lerobot
  version, so the first export after the upgrade finds none of the entries
  0.6.1 wrote and converts every event; later exports hit the new entries.
  The old entries stay in `.lerobot-cache/` until you delete them.
- **Merged quantiles are wider.** LeRobot computes quantiles (`q01`, `q10`,
  `q50`, `q90`, `q99`) per episode. To combine them into `meta/stats.json`,
  0.6 averaged each quantile across episodes, weighted by frame count; 0.7
  takes the envelope instead: each lower quantile (`q01`, `q10`, `q50`) is
  the smallest across episodes and each upper one (`q90`, `q99`) the largest.
  Over many episodes `q01` and `q99` come close to `min` and `max`, and
  `q50` is the smallest episode median, not a median of the dataset. This
  changes training only for policies that normalize with `QUANTILES`
  (`q01`/`q99`, for example pi0.5) or `QUANTILE10` (`q10`/`q90`);
  `MEAN_STD` and `MIN_MAX` use `mean`, `std`, `min` and `max`, which keep
  their meaning. Every export path (one writer, shards, the episode cache)
  combines episodes the same way, so the same events give the same stats
  either way. To normalize with dataset-wide quantiles instead, compute
  them from the data before training.
- **Per-episode statistics are computed in float64.** 0.6 computed them in
  float32, which could put the `std` of a nearly constant dimension off by
  an order of magnitude.

## Authoring a contract

Every invocation needs a contract YAML in the org's assets that describes
the streams, alignment, and transforms used to build each episode.
The full schema — top-level fields, observation / action / video specs,
selectors, alignment methods, transforms, role-based binding, and the list
of supported message types — is documented in [CONTRACT.md](CONTRACT.md),
and in the Roboto docs as
[Roboto to LeRobot Contract](https://docs.roboto.ai/reference/roboto-to-lerobot-contract.html).

A short worked example you can copy from is
[`contract_demo_reassemble.yaml`](example_notebook/contract_demo_reassemble.yaml).

## Development

See [DEVELOPING.md](DEVELOPING.md) for detailed information about developing this action, including:
- Project structure and key files
- Local invocation
- Adding dependencies (runtime, system, and development)
- Working with action parameters (including secrets)
- Handling input and output data
- Building and deploying to Roboto

## Deployment

Build and deploy both action variants (v2_1 and v3_0) to the Roboto Platform with:

```bash
$ ./scripts/deploy.sh
```

To deploy only one variant:

```bash
$ ./scripts/deploy.sh --variant v2_1
$ ./scripts/deploy.sh --variant v3_0
```

`deploy.sh` calls `build.sh` once per variant with the matching `--lerobot-version`
pin, pushes the image, and registers the action. To override the lerobot pin
per variant when smoke-testing a new patch release, set
`LEROBOT_V2_1_VERSION` / `LEROBOT_V3_0_VERSION` in the environment.
