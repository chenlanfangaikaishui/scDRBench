# Run from the repository root. Optional small test uses one original 100-cell condition.
root <- normalizePath(".", mustWork = TRUE)
sim_path <- file.path(root, "reproducibility", "original_R", "simulate data.R")
real_path <- file.path(root, "reproducibility", "original_R", "scRNAseq(1).R")
sim <- parse(sim_path, encoding = "UTF-8")
real <- parse(real_path, encoding = "UTF-8")
runner <- parse(file.path(root, "scripts", "prepare_paper_data.R"), encoding = "UTF-8")
stopifnot(length(sim) > 0L, length(real) > 0L, length(runner) > 0L)
cat("PASS: original sources and portable runner parse\n")
rscript <- file.path(R.home("bin"), "Rscript")
for (mode in c("simulate", "real")) {
  target <- file.path(root, paste0("__dry_run_should_not_exist_", mode))
  stopifnot(!file.exists(target))
  output <- system2(rscript, c("--vanilla", shQuote(file.path(root, "scripts", "prepare_paper_data.R")),
    mode, "--output-dir", shQuote(target), "--dry-run"), stdout = TRUE, stderr = TRUE)
  stopifnot(is.null(attr(output, "status")), !file.exists(target), any(grepl("DRY RUN", output, fixed = TRUE)))
  expected <- if (mode == "simulate") 19L else 4L
  stopifnot(sum(grepl("\\.h5ad$", trimws(output))) == expected)
  cat("PASS:", mode, "dry-run lists", expected, "outputs without writes\n")
}
# A nonempty existing output must be rejected even when dry-running.
output <- suppressWarnings(system2(rscript,
  c("--vanilla", shQuote(file.path(root, "scripts", "prepare_paper_data.R")), "real",
    "--output-dir", shQuote(file.path(root, "tests")), "--dry-run"), stdout = TRUE, stderr = TRUE))
stopifnot(identical(attr(output, "status"), 1L), any(grepl("Output directory is not empty", output, fixed = TRUE)))
cat("PASS: populated output directory rejected\n")
if ("--simulate-small" %in% commandArgs(trailingOnly = TRUE)) {
  suppressPackageStartupMessages(library(splatter))
  # Evaluate the original base-parameter expression, not a retyped replacement.
  assignment <- which(vapply(sim, function(x) is.call(x) && identical(x[[1L]], as.name("<-")) &&
    identical(x[[2L]], as.name("params")), logical(1)))
  stopifnot(length(assignment) == 1L)
  env <- new.env()
  eval(sim[[assignment]], env)
  base <- getParams(env$params, names = methods::slotNames(env$params))
  stopifnot(base$seed == 123456, base$nGenes == 5000, base$batchCells == 10000,
    base$de.prob == 0.1, identical(base$group.prob, rep(0.2, 5)))
  parameter_rows <- data.frame(parameter = names(base),
    value = vapply(base, function(x) paste(x, collapse = ";"), character(1)))
  stopifnot(nrow(parameter_rows) == length(base))
  p <- setParam(env$params, "batchCells", 100)
  a <- splatSimulate(p, method = "groups", verbose = FALSE)
  b <- splatSimulate(p, method = "groups", verbose = FALSE)
  stopifnot(nrow(a) == 5000L, ncol(a) == 100L,
    identical(SummarizedExperiment::assay(a, "counts"), SummarizedExperiment::assay(b, "counts")),
    length(unique(SummarizedExperiment::colData(a)$Group)) == 5L)
  cat("PASS: original Cells_100 condition generates 5000 genes x 100 cells / five groups, repeat counts identical\n")
}
cat("All requested R checks passed. H5AD export and real-data downloads are separate checks.\n")
