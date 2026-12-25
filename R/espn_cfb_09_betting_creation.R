suppressPackageStartupMessages({
  library(data.table); library(arrow); library(jsonlite); library(optparse); library(cli)
})
if (!exists("read_final_json")) source("R/_data_utils.R")

# A persisted odds number. Older auxes store it as a stringified one-element array ("[47.]",
# "[-7.5]") or a JSON list; as.numeric() alone made those NA. Mirrors cfb-raw's _odds_scalar and
# the Python reshaper's _odds_num.
.odds_num <- function(v) {
  if (is.list(v)) v <- if (length(v)) v[[1]] else NULL
  if (is.null(v) || length(v) == 0L || is.logical(v)) return(NA_real_)
  if (is.numeric(v)) return(as.numeric(v[[1]]))
  s <- trimws(strsplit(gsub("\\[|\\]", "", as.character(v[[1]])), ",", fixed = TRUE)[[1]][1])
  suppressWarnings(as.numeric(s))
}

# The game total; ESPN's 0 and -1 mean no provider quoted one.
.odds_total <- function(b) {
  total <- .odds_num(b[["over_under"]])
  if (is.na(total) || total <= 0) NA_real_ else total
}

# A persisted flag: a logical, "true"/"t"/"false"/"f" (any case), or a number; NA otherwise.
.odds_flag <- function(v) {
  if (is.list(v)) v <- if (length(v)) v[[1]] else NULL
  if (is.null(v) || length(v) == 0L) return(NA)
  v <- v[[1]]
  if (is.logical(v)) return(v)
  if (is.numeric(v)) return(v != 0)
  s <- tolower(trimws(as.character(v)))
  if (s %in% c("true", "t")) TRUE else if (s %in% c("false", "f")) FALSE else NA
}

# TRUE only when the betting aux saw a market total, never NA (ACC-2026-0112). cfb-raw's
# capture_betting persists over_under_available from the processor's flag; an aux banked before
# that key is read off the raw odds payloads it keeps: a non-null overUnder on a pickcenter / odds
# provider or a core-odds item (odds_core_items, odds_full$items). Without one, a total other than a
# processor default (55.5; 55.0 on the pickcenter path before sdv-py R828-3) still came from a
# market: the core odds endpoint's items were not always banked. A null over_under is never a market
# total. Every field is read with [[ ]]: `$` partial-matches a missing over_under to
# over_under_available.
.over_under_available <- function(b) {
  total <- .odds_total(b)
  if (is.na(total)) return(FALSE)
  flag <- .odds_flag(b[["over_under_available"]])
  if (!is.na(flag)) return(flag)
  full <- b[["odds_full"]]
  full_items <- if (!is.null(names(full))) full[["items"]] else full
  items <- c(b[["pickcenter"]], b[["odds"]], b[["odds_core_items"]], full_items)
  !(total %in% c(55.5, 55.0)) ||
    any(vapply(items, function(i) is.list(i) && !is.na(.odds_num(i[["overUnder"]])), logical(1)))
}

# One game-level betting row from the RESOLVED scalar odds fields of g$betting.
# The list payloads (odds/odds_full/pickcenter/predictor/against_the_spread/propbets) are
# kept only in the JSON, NOT in the rectangular release.
reshape_betting <- function(g) {
  b <- g[["betting"]]
  if (is.null(b)) return(data.frame())
  spread <- .odds_num(b[["game_spread"]])
  home_spread <- .odds_num(b[["home_team_spread"]])
  home_favorite <- .odds_flag(b[["home_favorite"]])
  # A quoted line is home-relative in both columns; where one aux has opposites, game_spread is
  # the quote (see the Python reshaper). A default line has opposite signs by design.
  if (isTRUE(.odds_flag(b[["game_spread_available"]])) && isTRUE(spread != 0 && home_spread == -spread)) {
    home_spread <- spread
    home_favorite <- spread < 0
  }
  data.frame(
    game_id               = as.integer(g$id),
    season                = as.integer(g$season),
    week                  = if (!is.null(g$week)) as.integer(g$week) else NA_integer_,
    game_spread           = spread,
    over_under            = .odds_total(b),
    home_favorite         = home_favorite,
    home_team_spread      = home_spread,
    game_spread_available = .odds_flag(b[["game_spread_available"]]),
    over_under_available  = .over_under_available(b),
    odds_source           = as.character(b[["odds_source"]] %||% NA),
    odds_provider         = as.character(b[["odds_provider"]] %||% NA),
    odds_line_type        = as.character(b[["odds_line_type"]] %||% NA),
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
