# line_odds fixtures

Real rows, cut 2026-12-26 for the tests of `python/betting/build_line_odds.py` (NM-0879). No values were edited.

- `archive_sample.parquet` (96 rows): 14 listings from `cfbfastR-data`'s `betting/parquet/cfb_line_odds.parquet`
  (seasons 2006 to 2019), every row of one book for each. 18 of the rows are whole-row repeats
  (Arkansas State at Nevada, 2018). Its columns and types are the archive's.
- `schedule_sample.parquet` (108 rows): the games among those teams in the same seasons, from cfbfastR-cfb-raw's
  `cfb/cfb_schedule_master.parquet`, with the columns the builder reads. ESPN's twin ids and postponed games are in it
  (UCLA at Stanford 2012 is both 323350024 and 400434781).

| listing | why it is here |
|---|---|
| Central Michigan@Purdue, 2007-09-15 and 2007-12-26 | the same teams met again in a bowl, listed the other way round |
| Tulsa@Hawaii, 2010-12-24 | bowl with the sides reversed, and an apostrophe in ESPN's name |
| Tulane@Louisiana-Lafayette, 2013-12-21 | bowl under an old school name |
| Texas-San Antonio@South Alabama, 2012-08-30 and 09-01 | one game listed under two dates |
| Stanford@UCLA and UCLA@Stanford, 2012 | two games six days apart |
| Memphis@UCF, 2017 | postponed September game and the December title game |
| Georgia Tech@Miami (FL), 2017-10-14 | postponed row beside the one that was played |
| North@South, 2016-01-30 | all-star game: keyed, no season type |
| Arkansas State@Nevada, 2018-12-29 | whole rows repeated |
