#!/usr/bin/env Rscript
# Mirror the rebuilt cfb_line_odds parquet to the legacy .rds the cfbfastR-data
# betting release ships (rds/cfb_lines_odds.rds). Run after betting.build_line_odds.
#
#   Rscript betting/write_rds.R            # default base = $CFBFASTR_DATA_ROOT/betting, else the sibling cfbfastR-data/betting
#   Rscript betting/write_rds.R <betting_base_dir>
suppressMessages(library(arrow))

args <- commandArgs(trailingOnly = TRUE)
# Same root as betting/_paths.py: $CFBFASTR_DATA_ROOT, else the cfbfastR-data checkout beside this repo
# (found from this script's own path, so the working directory does not matter).
root <- Sys.getenv("CFBFASTR_DATA_ROOT")
if (!nzchar(root)) {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  root <- file.path(dirname(dirname(dirname(dirname(normalizePath(script))))), "cfbfastR-data")
}
base <- if (length(args) >= 1) args[[1]] else file.path(root, "betting")

pq  <- file.path(base, "parquet", "cfb_line_odds.parquet")
if (!file.exists(pq)) {
  stop(pq, " does not exist: ", if (length(args) >= 1) "check <betting_base_dir>"
       else "set CFBFASTR_DATA_ROOT to the cfbfastR-data checkout root")
}
out <- file.path(base, "rds", "cfb_lines_odds.rds")

df <- as.data.frame(arrow::read_parquet(pq))
dir.create(dirname(out), showWarnings = FALSE, recursive = TRUE)
saveRDS(df, out)  # default gzip compression, matching the prior release
cat(sprintf("wrote %s: %d rows x %d cols (seasons %d-%d)\n",
            out, nrow(df), ncol(df), min(df$season, na.rm = TRUE), max(df$season, na.rm = TRUE)))
