# defensive_box_fill fixtures

Real released rows for `python/cfb_data_build/defensive_box_fill.py`, cut on 2026-12-25
from this repo's committed tree at `origin/main` `fbb8338`. Each file is every row of one
game; `player_box` keeps only the `interceptions` and `defensive` categories.

| fixture | rows | source | source sha256 |
| --- | --- | --- | --- |
| `adv_defensive_players_2012.parquet` | 16 | `cfb/adv_defensive_players/parquet/adv_defensive_players_2012.parquet` | `bbcdc8c337cfbc2895d2ac46be4c276a821906113d219f7bd07e78fb682b6c90` |
| `player_box_2012.parquet` | 3 | `cfb/player_box/parquet/player_box_2012.parquet` | `663ba50636946e2b8b1872230fecb81a6bb2a1428ebdf466ebbbed427b7b1e80` |
| `adv_team_2012.parquet` | 2 | `cfb/adv_team/parquet/adv_team_2012.parquet` | `ba07bd2c2768bb4bcc5329363f9a6fb1be926d901e4b20432f122dccb12f3c23` |
| `adv_defensive_players_2021.parquet` | 6 | `cfb/adv_defensive_players/parquet/adv_defensive_players_2021.parquet` | `dc15437d842c1ad8fd9e9d6aa97180bf4c94e2adea418486ff2fe73cbd336c89` |
| `player_box_2021.parquet` | 1 | `cfb/player_box/parquet/player_box_2021.parquet` | `6273461ffc8d0fc90cd4ad5325312aff1518e1dda6b83272f15ec677317bdab5` |
| `adv_team_2021.parquet` | 2 | `cfb/adv_team/parquet/adv_team_2021.parquet` | `6810c4ba000cfc35edf08323c36456f57f86ebac072869e26f9384b6f0f7cb43` |
| `adv_defensive_players_2024.parquet` | 7 | `cfb/adv_defensive_players/parquet/adv_defensive_players_2024.parquet` | `20e6c5a3e2f146533e9a119aea64d4af4daeee03b3c014cb808177a186492888` |
| `player_box_2024.parquet` | 41 | `cfb/player_box/parquet/player_box_2024.parquet` | `bb1a274fc97796555595a867b8827617e1d6d85118c591180d23a5e52cc1f187` |
| `adv_team_2024.parquet` | 2 | `cfb/adv_team/parquet/adv_team_2024.parquet` | `9dea539c1e148e73e136a9a4969e9b97c2304d614a1e4f5de65c68b2c6cd699d` |

The games:

- `323152579` (2012, Arkansas at South Carolina): the text names all three interceptions,
  as the box does. Nothing to fill.
- `401282219` (2021, Charlotte and Illinois): the text names no interceptor; the box has
  Keith Randolph's. The box charts no breakups for this game.
- `401641037` (2024, Western Kentucky and Toledo): the text names no breakup and two of the
  four interceptions, one as `Mathews`; the box has Devonte' Mathews with two, a third
  player's, and four breakups for Toledo.
