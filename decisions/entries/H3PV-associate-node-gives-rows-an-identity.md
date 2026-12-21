# H3PV — The node `associate` gives rows an identity; the limit `I` = 1 stays for the smoothers and `@prev`

**Status:** absorbed into [`graph.md#behaviour`](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/graph.md#behaviour), [`graph.md#validation-rules`](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/graph.md#validation-rules), [`associate.md#behaviour`](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/nodes/associate.md#behaviour), 2026-12-02 (user).

This entry supersedes [ADR-TH8E](TH8E-one-person-in-v2.md). Items 1 and 4 of that entry change.
Items 2 and 3 stay.

## Decision

1. **The node.** The pipeline spec has the node type `associate`, in the spec version 2.0.0
   ([Node: associate](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/nodes/associate.md#behaviour); skellyspecs ADR-A562). The package
   implements it in `skellytracker/core/pipelines/_runtime/node_associate.py`.
2. **Track ids.** Each `track_ids` value is -1 without an `associate` node. An `associate` node
   gives each present row a track id for each camera
   ([Behaviour](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/graph.md#behaviour)). This replaces item 1 of TH8E: "Each `track_ids` value
   stays -1. This version has no `associate` node type."
3. **The limit stays.** Each input of `smooth_boxes`, `smooth_keypoints` and `redetect_trigger`,
   and each `@prev` input, must have `I` = 1 (`V-pipeline.graph-11`,
   [Validation rules](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/graph.md#validation-rules)). The input of an `associate` node can have
   `I` > 1. This replaces item 4 of TH8E: "A later `associate` node type gives the rows an identity
   and removes the limit." The rule for `mediapipe_tasks` of item 3 of TH8E stays: the load rule
   does not apply to it.
4. **One camera.** A track id is local to one camera. No value links a track of one camera to a
   track of another camera, or a hand to a person.
5. **First use.** The built-in pipeline `mediapipe-hands-tasks` gives hands only, with the output
   key `hands`. Its value carries `side` and `track_ids`. The outputs `wholebody` and `holistic` do
   not change: they deliver no `track_ids`.

## Reason

- The user asked for a hands-only pipeline for an unknown number of people (2026-11-20), and
  decided its design on 2026-12-02: a port of the hand tracker of upstream `development`, with its
  defaults.
- Two or more hands of the same side can be in one image. Thus the side alone does not tell the
  rows apart.
- The limit stays because a smoother after `associate` still filters row `i`, and `associate` keeps
  the row order of its input. Row `i` can be another hand on the next frame. A smoother that
  follows a track id is a later change.

## Consequences

- A track can break on a small hand, and the hand then gets a new id. The implementation plan
  holds this as open work, under "Later item A".

## Evidence

- `tools/tests/test_package_vectors.py` runs the 12 cases of
  [`node.associate.yaml`](https://github.com/domisjustanumber/skellyspecs/blob/1e971bf9a5eb1920d55557f20016cc67285690be/tracker-pipelines/vectors/node.associate.yaml) through the package node. They agree
  (Windows, CPU, 2026-12-02).
