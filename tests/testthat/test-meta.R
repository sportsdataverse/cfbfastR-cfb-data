source(file.path("..", "..", "R", "_data_utils.R"))
for (f in c("09_betting", "10_schedules", "11_linescores", "12_power_index")) {
  source(file.path("..", "..", "R", sprintf("espn_cfb_%s_creation.R", f)))
}
g <- read_final_json(testthat::test_path("fixtures", "final_401628455.json"))

test_that("reshape_betting -> one self-describing game row", {
  df <- reshape_betting(g)
  expect_equal(nrow(df), 1L)
  expect_true(all(c("game_id", "season", "game_spread", "over_under", "odds_source") %in% names(df)))
  expect_equal(df$game_id, as.integer(g$id))
})

test_that("over_under_available: never NA, TRUE only for a market total (ACC-2026-0112)", {
  # 401628455's 55.5 is ESPN BET's total in odds_full$items, the same value as the default
  expect_identical(reshape_betting(g)$over_under_available, TRUE)
  edit <- function(...) {
    h <- g
    v <- list(...)
    for (n in names(v)) h$betting[n] <- list(v[[n]])
    reshape_betting(h)
  }
  expect_identical(edit(odds_full = list())$over_under_available, FALSE)
  expect_identical(edit(over_under_available = FALSE)$over_under_available, FALSE)
  # 322590152's aux: a 51.0 core-odds total whose items were not banked is still a market one
  expect_identical(edit(odds_full = list(), over_under = 51)$over_under_available, TRUE)
  expect_identical(edit(odds_full = list(), over_under = 55)$over_under_available, FALSE)
  expect_identical(edit(odds_full = list(), over_under_available = TRUE)$over_under_available, TRUE)
  # 322430041's aux stores its total as "[47.]": read as 47, a market total (cfb-raw's _odds_scalar)
  df <- edit(odds_full = list(), over_under = "[47.]", game_spread = "[-7.5]")
  expect_identical(c(df$over_under, df$game_spread), c(47, -7.5))
  expect_identical(df$over_under_available, TRUE)
  expect_identical(edit(odds_full = list(), over_under = "[55.5]")$over_under_available, FALSE)
  pick <- list(list(provider = list(id = "58"), spread = -48.5, overUnder = 55.5))
  expect_identical(edit(odds_full = list(), pickcenter = pick)$over_under_available, TRUE)
  # 0 and -1 mean no provider quoted a total (ACC-2026-0338)
  for (total in list(0, -1, "[0.]")) {
    df <- edit(over_under = total, over_under_available = TRUE)
    expect_identical(df$over_under, NA_real_)
    expect_identical(df$over_under_available, FALSE)
  }
  # a missing over_under is NA, never `$`-matched to over_under_available
  b <- g; b$betting[["over_under"]] <- NULL; b$betting$over_under_available <- TRUE
  df <- reshape_betting(b)
  expect_identical(df$over_under, NA_real_)
  expect_identical(df$over_under_available, FALSE)
})

test_that("a quoted spread decides the favorite; a default line is left alone (ACC-2026-0338)", {
  line <- function(available) {
    h <- g
    h$betting$game_spread <- "[-6.5]"
    h$betting$home_team_spread <- 6.5
    h$betting$home_favorite <- FALSE
    h$betting$game_spread_available <- available
    df <- reshape_betting(h)
    list(df$game_spread, df$home_team_spread, df$home_favorite)
  }
  expect_identical(line(TRUE), list(-6.5, -6.5, TRUE))
  expect_identical(line(FALSE), list(-6.5, 6.5, FALSE))
})

test_that("reshape_schedule_row -> one game-meta row with team ids", {
  df <- reshape_schedule_row(g)
  expect_equal(nrow(df), 1L)
  expect_true(all(c("game_id", "season", "week", "home_id", "away_id") %in% names(df)))
  expect_false(is.na(df$home_id))
  expect_false(is.na(df$away_id))
})

test_that("reshape_linescores -> long per-(team, period) rows when present", {
  df <- reshape_linescores(g)
  expect_s3_class(df, "data.frame")
  if (nrow(df) > 0) {
    expect_true(all(c("team_id", "period", "value", "game_id", "season") %in% names(df)))
    expect_true(all(df$game_id == as.integer(g$id)))
  }
})

test_that("reshape_power_index degrades to a data.frame", {
  df <- reshape_power_index(g)
  expect_s3_class(df, "data.frame")
})

test_that("captured core quote keeps its provider and period across reshapers", {
  replay <- read_final_json(testthat::test_path("..", "cfb_data_build", "fixtures", "core_401628455.json"))
  quote <- reshape_betting(replay)
  expect_identical(quote$odds_provider, "ESPN BET")
  expect_identical(quote$odds_line_type, "close")
  expect_equal(quote$game_spread, -48.5)
  expect_identical(reshape_betting(g)$odds_provider, NA_character_)
  expect_identical(reshape_betting(g)$odds_line_type, NA_character_)
})
