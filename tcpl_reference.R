# EPA fitting and discrete hitcalling. Model families share a training-derived cutoff.
args <- commandArgs(trailingOnly = TRUE)
source_dir <- if (length(args) >= 3L) args[3] else ""
input <- read.csv(args[1])

load_core <- function(source_dir) {
  if (!nzchar(source_dir)) return(asNamespace("tcplfit2"))
  env <- new.env(parent = globalenv())
  env$hessian <- numDeriv::hessian
  files <- file.path(source_dir, "R")
  load(file.path(files, "sysdata.rda"), envir = env)
  for (file in list.files(files, "\\.R$", full.names = TRUE)) sys.source(file, envir = env)
  env
}
core <- load_core(source_dir)
version <- if (nzchar(source_dir)) {
  read.dcf(file.path(source_dir, "DESCRIPTION"), fields = "Version")[1,1]
} else as.character(packageVersion("tcplfit2"))
run_row <- function(i) {
  sigma <- input$sigma[i]
  conc <- rep(c(.03,.1,.3,1,3,10,30,100),each=3)
  resp <- unlist(input[i,paste0("r",1:24)],use.names=FALSE)
  fit <- tryCatch(suppressWarnings(core$tcplfit2_core(conc,resp,sigma,
                  fitmodels=c("cnst","hill","pow","poly1","exp2","exp5"))),
                  error=function(e) NULL)
  if (is.null(fit)) return(list(bmd1=NA_real_,bmd2=NA_real_,model=NA_character_,failed=TRUE))
  extract <- function(scale) {
    summary <- tryCatch(suppressWarnings(core$tcplhit2_core(
      fit,conc,resp,sigma,sigma,bmr_scale=scale,conthits=FALSE,aicc=TRUE,
      bmd_low_bnd=NULL,bmd_up_bnd=NULL)), error=function(e) NULL)
    if (is.null(summary)) return(list(value=NA_real_, model=NA_character_, error=TRUE))
    valid <- isTRUE(summary$hitcall==1) && isTRUE(summary$bmd>=min(conc)/sqrt(10)) &&
             isTRUE(summary$bmd<=max(conc)*sqrt(10))
    list(value=if (valid) summary$bmd else NA_real_,model=summary$fit_method,error=FALSE)
  }
  low <- extract(1)
  high <- extract(2)
  list(bmd1=low$value,bmd2=high$value,model=high$model,failed=low$error || high$error)
}
results <- lapply(seq_len(nrow(input)),run_row)
output <- do.call(rbind,lapply(results,as.data.frame))
output$version <- version
write.csv(output,args[2],row.names=FALSE)
