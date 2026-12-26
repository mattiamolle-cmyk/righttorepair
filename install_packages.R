# Install required CRAN packages for R replication
pkgs <- c("MASS", "survival", "brant", "boot", "pROC", "nnet", "survey", "sandwich", "lmtest")
to_install <- pkgs[!(pkgs %in% installed.packages()[, "Package"])]
if (length(to_install) > 0) {
  install.packages(to_install, repos = "https://cloud.r-project.org")
}
cat("All required R packages are installed.\n")
