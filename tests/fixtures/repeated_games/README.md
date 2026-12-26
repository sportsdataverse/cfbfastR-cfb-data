# Games released under two ids (ACC-2026-0121)

Captured 2026-12-25. `schedules_released.parquet` holds 26 rows of the released
`cfb_schedules_{season}.parquet` (sportsdataverse-data, tag `cfb_schedules`) as they were
before the fix. All 26 seasons held 30 such games.

| dropped id | kept id | what the two rows are |
| --- | --- | --- |
| 63826, 63837 (2004) | 242552754, 243252065 | CFBD's own placeholder beside ESPN's id |
| 400361387 (2008) | 282430099 | a second ESPN id, both from CFBD |
| 400433825 (2012) | 323352309 | a second ESPN id; only the dropped row names Ford Field |
| 400434781 (2012) | 323350024 | the same, for the Pac-12 title game |
| 400520954 (2013) | 333550309 | the same, with home and away the other way round |
| 401552884 (2023) | 401612659 | an id ESPN replaced; no score, a day later |
| 401806686 (2025) | 401833370 | an id ESPN replaced; both rows scored |
| 401873412 (2026) | 401908984 | an id ESPN replaced; completed, no score |

ESPN's play-by-play exists for every kept id of 2008 to 2013 and for none of the dropped
ones. ESPN's game summary answers for the kept ids of 2023 to 2026 only.

Rows that must stay: 63840 (a placeholder with no other row), 242502390 and 401019471
(postponed, beside 242542390 and 401079833, the games that were played), 323290026 (Stanford
at UCLA a week before the Pac-12 title game) and 401285267 and 401285268 (two games six days
apart, the closest rematch in the files).

`rhode_island_released.parquet` holds 11 rows of the same release, captured the same evening after its rebuild: Rhode Island's
five home games of 2005 that are listed twice (`…0227` at Rhode Island, `…2519` with Rhodes College at home; same
kickoff, opponent, score and Meade Stadium), and one real Rhodes home game of 2026. The files of 2004 to 2008 held 22 such
pairs, and no other season held one.
