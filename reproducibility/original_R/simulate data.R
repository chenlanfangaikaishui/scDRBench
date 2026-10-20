library(splatter)
library(dplyr)
params<-newSplatParams(seed=123456,nGenes=5000,batchCells=10000,group.prob=c(0.2, 0.2, 0.2, 0.2, 0.2),de.prob=0.1)
# Simulated data: eight cell types
group.prob.8<-rep(1/8, 8)
params_8<-setParam(params, "group.prob", group.prob.8)
sim_data_8 <- splatSimulate(params_8, method = "groups", verbose = FALSE)
# saveRDS(sim_data_8,"/home/stat-clf/sim_data_Dropout/cluster_8.rds")
# Simulated data: thirteen cell types
group.prob.13 <- rep(1, 13)# Historical review note: verify this setting when inspecting the simulation design.
group.prob.13 <- group.prob.13 / sum(group.prob.13)  # Normalize the group probabilities to sum to one.
params_13 <- setParam(params, "group.prob", group.prob.13)
sim_data_13 <- splatSimulate(params_13, method = "groups", verbose = FALSE)
# saveRDS(sim_data_13,"/home/stat-clf/sim_data_Dropout/cluster_13.rds")
# Simulated data: three cell types
group.prob.3 <- rep(1/3, 3)
params_3 <- setParam(params, "group.prob", group.prob.3)
sim_data_3<- splatSimulate(params_3, method = "groups", verbose = FALSE)
# saveRDS(sim_data_3,"/home/stat-clf/sim_data_Dropout/cluster_3.rds")
# Simulated data: eighteen cell types
group.prob.18 <- rep(1/18, 18)
params_18<- setParam(params, "group.prob", group.prob.18)
sim_data_18<- splatSimulate(params_18, method = "groups", verbose = FALSE)
# saveRDS(sim_data_18,"/home/stat-clf/sim_data_Dropout/cluster_18.rds")
# Simulated data: twenty-three cell types
group.prob.23 <- rep(1/23, 23)
params_23<- setParam(params, "group.prob", group.prob.23)
sim_data_23<- splatSimulate(params_23, method = "groups", verbose = FALSE)
# saveRDS(sim_data_23,"/home/stat-clf/sim_data_Dropout/cluster_23.rds")
# Simulated data: 100, 1000, 5000, 50000 and 100000 cells
batchCells_set<-c(100,1000,5000,50000,100000)
batchCells_list<-list()
for ( k in batchCells_set) {
  batchCells_params<-setParam(params,"batchCells",k)
  sim_batchCells<- splatSimulate(batchCells_params, method = "groups", verbose = FALSE)
  batchCells_list[[as.character(k)]] <- sim_batchCells  # Optionally use the batchCells value as the list name.
}
Cells_100<-batchCells_list[[1]]
Cells_1000<-batchCells_list[[2]]
Cells_5000<-batchCells_list[[3]]
Cells_50000<-batchCells_list[[4]]
Cells_100000<-batchCells_list[[5]]
# saveRDS(Cells_100,"/home/stat-clf/sim_data_Dropout/Cells_100.rds")
# saveRDS(Cells_1000,"/home/stat-clf/sim_data_Dropout/Cells_1000.rds")
# saveRDS(Cells_5000,"/home/stat-clf/sim_data_Dropout/Cells_5000.rds")
# saveRDS(Cells_50000,"/home/stat-clf/sim_data_Dropout/Cells_50000.rds")
# saveRDS(Cells_100000,"/home/stat-clf/sim_data_Dropout/Cells_100000.rds")
# Simulated data: 100, 1000 and 10000 genes
nGene_set<-c(100,1000,10000)
nGene_list<-list()
for (m in nGene_set) {
  nGene_params<-setParam(params,"nGenes",m)
  sim_Genes<-splatSimulate(nGene_params,method = "groups", verbose = FALSE)
  nGene_list[[as.character(m)]]<-sim_Genes
}
Gene_100<-nGene_list[[1]]
Gene_1000<-nGene_list[[2]]
Gene_10000<-nGene_list[[3]]
# saveRDS(Gene_100,"/home/stat-clf/sim_data_Dropout/Gene_100.rds")
# saveRDS(Gene_1000,"/home/stat-clf/sim_data_Dropout/Gene_1000.rds")
# saveRDS(Gene_10000,"/home/stat-clf/sim_data_Dropout/Gene_10000.rds")
# Simulated data: differentially expressed gene proportions of 0.01, 0.1 and 0.3
de.prob_set<-c(0.01,0.1,0.3)# Weak-, intermediate- (realistic scenario), and strong-signal settings
de.prob_list<-list()
for (n in de.prob_set) {
  de.prob_params<-setParam(params,"de.prob",n)
  sim_de.prob<-splatSimulate(de.prob_params,method = "groups",verbose = FALSE)
  de.prob_list[[as.character(n)]]<-sim_de.prob
}
de.prob_0.01<-de.prob_list[[1]]
de.prob_0.1<-de.prob_list[[2]]
de.prob_0.3<-de.prob_list[[3]]
# saveRDS(de.prob_0.01,"/home/stat-clf/sim_data_Dropout/de.prob_0.01.rds")
# saveRDS(de.prob_0.1,"/home/stat-clf/sim_data_Dropout/de.prob_0.1.rds")
# saveRDS(de.prob_0.3,"/home/stat-clf/sim_data_Dropout/de.prob_0.3.rds")
# Simulated data: dropout.mid values of 0.2, 0.5 and 0.8
Dropout.mid_params<-c(0.2,0.5,0.8)
Dropout_list<-list()
for (i in Dropout.mid_params) {
  Dropout_params<-setParam(params,"dropout.type", "experiment") %>% setParam("dropout.shape", -1) %>% setParam("dropout.mid",i)
  sim_Dropout<-splatSimulate(Dropout_params,method = "groups",verbose = FALSE)
  Dropout_list[[as.character(i)]]<-sim_Dropout
}
Dropout_0.2 <- Dropout_list[[1]]
Dropout_0.5 <- Dropout_list[[2]]
Dropout_0.8 <- Dropout_list[[3]]
# saveRDS(Dropout_0.2,"/home/stat-clf/sim_data_Dropout/Dropout_0.2.rds")
# saveRDS(Dropout_0.5,"/home/stat-clf/sim_data_Dropout/Dropout_0.5.rds")
# saveRDS(Dropout_0.8,"/home/stat-clf/sim_data_Dropout/Dropout_0.8.rds")
library(SingleCellExperiment)
library(anndataR)

# ============================================================
# 1. Input / output directories
# ============================================================

input_dir <- "/home/stat-clf/sim_data_Dropout/"

output_dir <- "/home/stat-clf/simulate_data_h5ad"

dir.create(
  output_dir,
  recursive = TRUE,
  showWarnings = FALSE
)


# ============================================================
# 2. Find all RDS files
# ============================================================

rds_files <- list.files(
  input_dir,
  pattern = "\\.rds$",
  full.names = TRUE
)

rds_files <- sort(rds_files)

cat(
  "Found",
  length(rds_files),
  "RDS files\n"
)


# ============================================================
# 3. Convert each Splatter RDS to H5AD
# ============================================================

for (rds_file in rds_files) {
  
  cat(
    "\n========================================\n"
  )
  
  cat(
    "Processing:",
    basename(rds_file),
    "\n"
  )
  
  
  # ----------------------------------------------------------
  # Read Splatter object
  # ----------------------------------------------------------
  
  sce <- readRDS(
    rds_file
  )
  
  
  # ----------------------------------------------------------
  # Basic checks
  # ----------------------------------------------------------
  
  if (!inherits(
    sce,
    "SingleCellExperiment"
  )) {
    
    stop(
      basename(rds_file),
      " is not a SingleCellExperiment object."
    )
  }
  
  
  if (!"counts" %in% assayNames(sce)) {
    
    stop(
      basename(rds_file),
      " does not contain a counts assay."
    )
  }
  
  
  cat(
    "Genes:",
    nrow(sce),
    "\n"
  )
  
  cat(
    "Cells:",
    ncol(sce),
    "\n"
  )
  
  cat(
    "Assays:",
    paste(
      assayNames(sce),
      collapse = ", "
    ),
    "\n"
  )
  
  
  # ----------------------------------------------------------
  # Make cell names unique if necessary
  # ----------------------------------------------------------
  
  if (anyDuplicated(colnames(sce)) > 0) {
    
    colnames(sce) <- make.unique(
      colnames(sce),
      sep = "_dup"
    )
  }
  
  
  # ----------------------------------------------------------
  # Make gene names unique if necessary
  # ----------------------------------------------------------
  
  if (anyDuplicated(rownames(sce)) > 0) {
    
    rownames(sce) <- make.unique(
      rownames(sce),
      sep = "_dup"
    )
  }
  
  
  # ----------------------------------------------------------
  # Output file name
  # xxx.rds -> xxx.h5ad
  # ----------------------------------------------------------
  
  base_name <- tools::file_path_sans_ext(
    basename(rds_file)
  )
  
  output_file <- file.path(
    output_dir,
    paste0(
      base_name,
      ".h5ad"
    )
  )
  
  
  # ----------------------------------------------------------
  # Write H5AD
  #
  # counts -> adata.X
  # colData -> adata.obs
  # rowData -> adata.var
  #
  # layers_mapping = FALSE avoids duplicating the large
  # count matrix in both X and layers.
  # ----------------------------------------------------------
  
  anndataR::write_h5ad(
    object = sce,
    path = output_file,
    x_mapping = "counts",
    layers_mapping = FALSE,
    obs_mapping = TRUE,
    var_mapping = TRUE,
    obsm_mapping = FALSE,
    varm_mapping = FALSE,
    obsp_mapping = FALSE,
    varp_mapping = FALSE,
    uns_mapping = FALSE,
    compression = "gzip",
    mode = "w"
  )
  
  
  cat(
    "Saved:",
    output_file,
    "\n"
  )
}

