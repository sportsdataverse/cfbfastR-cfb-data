suppressPackageStartupMessages({
  library(data.table); library(arrow); library(jsonlite); library(optparse); library(cli)
})
if (!exists("read_final_json")) source("R/_data_utils.R")

# TRUE only when the betting aux saw a market total, never NA (ACC-2026-0112). cfb-raw's
# capture_betting persists over_under_available from the processor's flag; an aux banked before
# that key is read off the raw odds payloads it keeps: a non-null overUnder on a pickcenter / odds
# provider or a core-odds item (odds_core_items, odds_full$items). Without one, a total other than a
# processor default (55.5; 55.0 on the pickcenter path before sdv-py R828-3) still came from a market:
# the core odds endpoint's items were not always banked. A null over_under is never a market total. [[ ]], not $: `$` partial-matches
# a missing over_under to over_under_available.
.over_under_available <- function(b) {
  num <- function(v) if (is.null(v)) NA_real_ else suppressWarnings(as.numeric(v[[1]]))
  total <- num(b[["over_under"]])
  if (is.na(total)) return(FALSE)
  flag <- if (is.null(b[["over_under_available"]])) NA else as.logical(b[["over_under_available"]][[1]])
  if (!is.na(flag)) return(flag)
  full <- b[["odds_full"]]
  full_items <- if (!is.null(names(full))) full[["items"]] else full
  items <- c(b[["pickcenter"]], b[["odds"]], b[["odds_core_items"]], full_items)
  !(total %in% c(55.5, 55.0)) ||
    any(vapply(items, function(i) is.list(i) && !is.na(num(i[["overUnder"]])), logical(1)))
}

# One game-level betting row from the RESOLVED scalar odds fields of g$betting.
# The list payloads (odds/odds_full/pickcenter/predictor/against_the_spread/propbets) are
# kept only in the JSON, NOT in the rectangular release.
reshape_betting <- function(g) {
  b <- g$betting
  if (is.null(b)) return(data.frame())
  data.frame(
    game_id               = as.integer(g$id),
    season                = as.integer(g$season),
    week                  = if (!is.null(g$week)) as.integer(g$week) else NA_integer_,
    game_spread           = as.numeric(b$game_spread %||% NA),
    over_under            = as.numeric(b$over_under %||% NA),
    home_favorite         = as.logical(b$home_favorite %||% NA),
    home_team_spread      = as.numeric(b$home_team_spread %||% NA),
    game_spread_available = as.logical(b$game_spread_available %||% NA),
    over_under_available  = .over_under_available(b),
    odds_source           = as.character(b$odds_source %||% NA),
    stringsAsFactors = FALSE
  )
}

build_betting_season <- function(season, master = fetch_master_local(), live = TRUE, publish = TRUE) {
  build_season(season, "betting", "betting", "espn_cfb_betting", reshape_betting,
               master = master, live = live, publish = publish)
}

main <- function() {
  opt <- optparse::parse_args(optparse::OptionParser(option_list = list(
    optparse::make_option(c("-s", "--start_year"), type = "integer"),
    optparse::make_option(c("-e", "--end_year"), type = "integer"))))
  master <- fetch_master_local()
  for (y in opt$start_year:opt$end_year) build_betting_season(y, master = master, live = TRUE)
}
if (sys.nframe() == 0L && length(commandArgs(trailingOnly = TRUE)) > 0L) main()
