# WhoScored event-level outputs

The season cleaner writes `events/normalized_events.parquet` (one row per source event) and `events/inferred_carries.parquet` (one row per inferred carry). Both are listed in `audits/table_manifest.csv`. Original qualifiers and coordinates remain in the normalized events.

For passes, `pass_distance_m` and `pass_angle_degrees` use a 105 x 68 metre pitch; the angle is measured from the positive x-axis toward positive y. `pass_direction` uses a one-unit x tolerance. Geometry is null when any coordinate is missing. Coordinate availability flags distinguish missing data from negative classification flags. Cross, corner, through-ball, long-ball and assisted-shot flags reflect WhoScored qualifiers.

Progressive passes are successful passes advancing at least 10 x units on the 0–100 scale. Final-third and penalty-area entry flags require successful passes and start outside the relevant area. Coordinates follow the provider's attacking orientation, as assumed by the existing aggregate metrics.

Carries are estimates, not recorded tracking: consecutive same-team events in the same match and period must be 1–10 seconds apart, involve a current on-ball touch by an identified player, avoid set pieces, and cover 3–60 metres. A preceding pass must be successful. The previous endpoint is used as the start, falling back to its start location if missing. The carry belongs to the player on the later event. `start_event_id` and `end_event_id` link the source events. Progressive carries advance at least 10 x units; area entries use the same boundaries as pass entries. These estimates do not establish possession or a pass recipient.

Run the cleaner for each season with `python -m fpl_assistant.providers.whoscored.clean.whoscored_cleaner --league "ENG-Premier League" --season 2025-2026`; existing output requires `--force` and partial coverage requires `--allow-partial`.
