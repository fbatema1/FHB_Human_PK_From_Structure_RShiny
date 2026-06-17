##############################################################################
# shiny/R/poppk_model.R
# =====================
# Generates editable nlmixr2 / rxode2 population-PK model code.
#
# Philosophy ("Wadhams proposes, the expert disposes"): Wadhams establishes a
# sensible STARTING model — structural form + initial estimates seeded from the
# NCA results — and presents the actual nlmixr2 model code so the pharmacometrician
# can read, audit, and edit it before fitting.
#
# These functions return model code as a STRING (no nlmixr2/rxode2 dependency in
# the app — the fit itself runs on the compute backend).
##############################################################################

# ── Seed initial estimates from NCA results (median CL / V over subjects) ─────
# results  the tidy NCA results data.frame (cols like "CL (mL/h)", "Vss (mL)")
# Returns list(cl, v) in the standardised mL/h and mL basis; NULL-safe defaults.
poppk_seed_from_nca <- function(results = NULL) {
  pick <- function(df, pat, default) {
    if (is.null(df)) return(default)
    col <- grep(pat, names(df), value = TRUE)[1]
    if (is.na(col)) return(default)
    v <- suppressWarnings(stats::median(as.numeric(df[[col]]), na.rm = TRUE))
    if (!is.finite(v) || v <= 0) default else v
  }
  list(
    cl = pick(results, "^CL ",  5),     # mL/h
    v  = pick(results, "^Vss ", 20)     # mL
  )
}

# ── Generate the model code ───────────────────────────────────────────────────
# structure  "1cmt" | "2cmt"
# route      "iv"   | "oral"
# cl, v, q, v2, ka  initial estimates (CL/V parameterisation)
# error      "prop" | "add" | "combined"
generate_poppk_model <- function(structure = "1cmt", route = "iv",
                                 cl = 5, v = 20, q = 2, v2 = 40, ka = 1,
                                 error = "prop") {
  fmt <- function(x) formatC(signif(x, 4), format = "g")
  L   <- function(x) sprintf("log(%s)", fmt(x))

  # Error model line + its ini params
  err_ini <- switch(error,
    prop     = "    prop.sd <- 0.2          # proportional error",
    add      = "    add.sd  <- 1            # additive error",
    combined = "    add.sd  <- 1            # additive error\n    prop.sd <- 0.2          # proportional error")
  err_model <- switch(error,
    prop     = "    cp ~ prop(prop.sd)",
    add      = "    cp ~ add(add.sd)",
    combined = "    cp ~ add(add.sd) + prop(prop.sd)")

  # ── ini{} block ────────────────────────────────────────────────────────────
  ini <- c("  ini({")
  if (structure == "1cmt") {
    ini <- c(ini,
      sprintf("    tcl <- %s          # log CL (mL/h)", L(cl)),
      sprintf("    tv  <- %s          # log V  (mL)",  L(v)))
    if (route == "oral") ini <- c(ini, sprintf("    tka <- %s          # log ka (1/h)", L(ka)))
    ini <- c(ini,
      "    eta.cl ~ 0.1            # IIV on CL",
      "    eta.v  ~ 0.1            # IIV on V")
  } else {  # 2cmt
    ini <- c(ini,
      sprintf("    tcl <- %s          # log CL (mL/h)", L(cl)),
      sprintf("    tv1 <- %s          # log V1 (mL)",   L(v)),
      sprintf("    tq  <- %s          # log Q  (mL/h)", L(q)),
      sprintf("    tv2 <- %s          # log V2 (mL)",   L(v2)))
    if (route == "oral") ini <- c(ini, sprintf("    tka <- %s          # log ka (1/h)", L(ka)))
    ini <- c(ini,
      "    eta.cl ~ 0.1            # IIV on CL",
      "    eta.v1 ~ 0.1            # IIV on V1")
  }
  ini <- c(ini, err_ini, "  })")

  # ── model{} block ──────────────────────────────────────────────────────────
  mdl <- c("  model({")
  if (structure == "1cmt") {
    mdl <- c(mdl,
      "    cl <- exp(tcl + eta.cl)",
      "    v  <- exp(tv  + eta.v)")
    if (route == "oral") {
      mdl <- c(mdl,
        "    ka <- exp(tka)",
        "    d/dt(depot)  <- -ka * depot",
        "    d/dt(center) <-  ka * depot - (cl/v) * center")
    } else {
      mdl <- c(mdl, "    d/dt(center) <- -(cl/v) * center")
    }
    mdl <- c(mdl, "    cp <- center / v")
  } else {  # 2cmt
    mdl <- c(mdl,
      "    cl <- exp(tcl + eta.cl)",
      "    v1 <- exp(tv1 + eta.v1)",
      "    q  <- exp(tq)",
      "    v2 <- exp(tv2)",
      "    k10 <- cl/v1",
      "    k12 <- q/v1",
      "    k21 <- q/v2")
    if (route == "oral") {
      mdl <- c(mdl,
        "    ka <- exp(tka)",
        "    d/dt(depot)      <- -ka * depot",
        "    d/dt(center)     <-  ka * depot - (k10 + k12) * center + k21 * peripheral",
        "    d/dt(peripheral) <-  k12 * center - k21 * peripheral")
    } else {
      mdl <- c(mdl,
        "    d/dt(center)     <- -(k10 + k12) * center + k21 * peripheral",
        "    d/dt(peripheral) <-  k12 * center - k21 * peripheral")
    }
    mdl <- c(mdl, "    cp <- center / v1")
  }
  mdl <- c(mdl, err_model, "  })")

  fn <- sprintf("%s_%s", structure, route)
  paste(c(
    sprintf("# Wadhams-generated starting model — %s, %s administration.",
            ifelse(structure == "1cmt", "1-compartment", "2-compartment"),
            ifelse(route == "iv", "IV", "oral")),
    "# Initial estimates seeded from NCA. Edit freely before fitting.",
    sprintf("%s <- function() {", fn),
    ini, mdl, "}"
  ), collapse = "\n")
}
