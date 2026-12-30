# The presentation scripts read the plain .csv of the season tables. The old .csv.gz
# copies are stale and are being removed from the releases (NM-0771), and no season from
# 2026 on has one.
source(testthat::test_path("..", "..", "R", "presentation", "_summary_paths.R"))

readers <- list(
  team_summaries = read_team_summaries,
  percentiles    = read_percentiles,
  passing        = read_passing,
  rushing        = read_rushing,
  receiving      = read_receiving
)

test_that("each reader downloads the season's .csv from its release", {
  withr::local_dir(withr::local_tempdir())
  urls <- character()
  fake_download <- function(url, destfile, ...) {
    urls <<- c(urls, url)
    writeLines(c("pctile,EPAplay", "0.5,0.02"), destfile)
    invisible(0L)
  }
  testthat::local_mocked_bindings(download.file = fake_download, .package = "utils")

  for (read in readers) {
    expect_equal(read(2026)$EPAplay, 0.02)
  }
  expect_equal(
    urls,
    sprintf("%s/espn_cfb_%s/cfb_%s_2026.csv", SDV_DATA_RELEASE_BASE, names(readers), names(readers))
  )
})

test_that("a .csv built in the same run wins over the release", {
  withr::local_dir(withr::local_tempdir())
  testthat::local_mocked_bindings(
    download.file = function(...) stop("should not download"),
    .package = "utils"
  )
  dir.create("cfb/percentiles/csv", recursive = TRUE)
  writeLines(c("pctile,EPAplay", "0.5,0.03"), "cfb/percentiles/csv/cfb_percentiles_2025.csv")

  expect_equal(read_percentiles(2025)$EPAplay, 0.03)
})
