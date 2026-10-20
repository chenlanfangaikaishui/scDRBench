library(Seurat)
library(SingleCellExperiment)
library(scRNAseq)
library(Matrix)


# ============================================================
# 1. Load real scRNA-seq datasets
# ============================================================

# ------------------------------------------------------------
# ZilionisLung: human lung cancer
# ------------------------------------------------------------

ZilionisLung <- ZilionisLungData(
  which = "human",
  ensembl = FALSE,
  location = TRUE,
  filter = FALSE,
  legacy = FALSE
)


# ------------------------------------------------------------
# BacherTCell: human T cells
# Use cells retained in the original final analysis
# ------------------------------------------------------------

BacherTCell <- BacherTCellData(
  filtered = TRUE,
  ensembl = FALSE,
  location = TRUE,
  legacy = FALSE
)


# ------------------------------------------------------------
# ZeiselBrain: mouse brain
# ------------------------------------------------------------

ZeiselBrain <- ZeiselBrainData(
  ensembl = FALSE,
  location = TRUE,
  legacy = FALSE
)


# ------------------------------------------------------------
# BunisHSPC: human HSPCs
# Use cells retained in the original final analysis
# ------------------------------------------------------------

BunisHSPC <- BunisHSPCData(
  filtered = TRUE,
  legacy = FALSE
)


# ============================================================
# 2. Check original count matrices
# ============================================================

assayNames(ZilionisLung)
assayNames(BacherTCell)
assayNames(ZeiselBrain)
assayNames(BunisHSPC)

dim(assay(ZilionisLung, "counts"))
dim(assay(BacherTCell, "counts"))
dim(assay(ZeiselBrain, "counts"))
dim(assay(BunisHSPC, "counts"))


# ============================================================
# 3. Convert SingleCellExperiment objects to Seurat objects
#
# - Use raw count matrices
# - Preserve original cell metadata
# - Make cell names unique
# - Make feature names Seurat-compatible and unique
# ============================================================

create_seurat_from_sce <- function(sce, project_name) {
  
  counts <- assay(
    sce,
    "counts"
  )
  
  # ----------------------------------------------------------
  # Make cell names unique
  # ----------------------------------------------------------
  
  cell_names <- make.unique(
    colnames(counts),
    sep = "_dup"
  )
  
  colnames(counts) <- cell_names
  
  
  # ----------------------------------------------------------
  # Make feature names compatible with Seurat
  # Seurat converts "_" to "-"
  # ----------------------------------------------------------
  
  feature_names <- gsub(
    "_",
    "-",
    rownames(counts),
    fixed = TRUE
  )
  
  feature_names <- make.unique(
    feature_names,
    sep = ".dup"
  )
  
  rownames(counts) <- feature_names
  
  
  # ----------------------------------------------------------
  # Prepare cell metadata
  # ----------------------------------------------------------
  
  meta <- as.data.frame(
    colData(sce)
  )
  
  rownames(meta) <- cell_names
  
  
  # ----------------------------------------------------------
  # Create Seurat object
  # No filtering is performed during object creation
  # ----------------------------------------------------------
  
  seu <- CreateSeuratObject(
    counts = counts,
    assay = "RNA",
    meta.data = meta,
    project = project_name,
    min.cells = 0,
    min.features = 0
  )
  
  return(seu)
}


# ============================================================
# 4. Create Seurat objects
# ============================================================

ZilionisLung_seurat <- create_seurat_from_sce(
  ZilionisLung,
  "ZilionisLung"
)

BacherTCell_seurat <- create_seurat_from_sce(
  BacherTCell,
  "BacherTCell"
)

ZeiselBrain_seurat <- create_seurat_from_sce(
  ZeiselBrain,
  "ZeiselBrain"
)

BunisHSPC_seurat <- create_seurat_from_sce(
  BunisHSPC,
  "BunisHSPC"
)


# ============================================================
# 5. Check duplicated feature and cell names
# ============================================================

anyDuplicated(
  rownames(ZilionisLung_seurat)
)

anyDuplicated(
  colnames(ZilionisLung_seurat)
)

anyDuplicated(
  rownames(BacherTCell_seurat)
)

anyDuplicated(
  colnames(BacherTCell_seurat)
)

anyDuplicated(
  rownames(ZeiselBrain_seurat)
)

anyDuplicated(
  colnames(ZeiselBrain_seurat)
)

anyDuplicated(
  rownames(BunisHSPC_seurat)
)

anyDuplicated(
  colnames(BunisHSPC_seurat)
)

# All results should be 0


# ============================================================
# 6. Record dimensions before preprocessing
# ============================================================

dim_before <- data.frame(
  Dataset = c(
    "ZilionisLung",
    "BacherTCell",
    "ZeiselBrain",
    "BunisHSPC"
  ),
  
  Genes = c(
    nrow(ZilionisLung_seurat),
    nrow(BacherTCell_seurat),
    nrow(ZeiselBrain_seurat),
    nrow(BunisHSPC_seurat)
  ),
  
  Cells = c(
    ncol(ZilionisLung_seurat),
    ncol(BacherTCell_seurat),
    ncol(ZeiselBrain_seurat),
    ncol(BunisHSPC_seurat)
  )
)

print(dim_before)


# ============================================================
# 7. Calculate cell-level QC metrics
# ============================================================

add_qc_metrics <- function(seu) {
  
  counts <- GetAssayData(
    seu,
    assay = "RNA",
    layer = "counts"
  )
  
  seu$nCount_RNA <- Matrix::colSums(
    counts
  )
  
  seu$nFeature_RNA <- Matrix::colSums(
    counts > 0
  )
  
  return(seu)
}


ZilionisLung_seurat <- add_qc_metrics(
  ZilionisLung_seurat
)

BacherTCell_seurat <- add_qc_metrics(
  BacherTCell_seurat
)

ZeiselBrain_seurat <- add_qc_metrics(
  ZeiselBrain_seurat
)

BunisHSPC_seurat <- add_qc_metrics(
  BunisHSPC_seurat
)


# ============================================================
# 8. Calculate mitochondrial transcript percentages
# ============================================================


# ------------------------------------------------------------
# 8.1 ZilionisLung
# Human gene symbols
# ------------------------------------------------------------

ZilionisLung_seurat[["percent.mt"]] <-
  PercentageFeatureSet(
    ZilionisLung_seurat,
    pattern = "^MT-",
    assay = "RNA"
  )


# ------------------------------------------------------------
# 8.2 BacherTCell
# Human gene symbols
# ------------------------------------------------------------

BacherTCell_seurat[["percent.mt"]] <-
  PercentageFeatureSet(
    BacherTCell_seurat,
    pattern = "^MT-",
    assay = "RNA"
  )


# ------------------------------------------------------------
# 8.3 ZeiselBrain
# Use featureType annotation supplied by scRNAseq
# ------------------------------------------------------------

table(
  rowData(ZeiselBrain)$featureType,
  useNA = "ifany"
)

mt_zeisel_index <-
  !is.na(rowData(ZeiselBrain)$featureType) &
  tolower(rowData(ZeiselBrain)$featureType) %in%
  c("mito", "mitochondrial")


mt_zeisel <- rownames(
  ZeiselBrain_seurat
)[mt_zeisel_index]


length(mt_zeisel)

head(
  mt_zeisel,
  20
)


ZeiselBrain_seurat[["percent.mt"]] <-
  PercentageFeatureSet(
    ZeiselBrain_seurat,
    features = mt_zeisel,
    assay = "RNA"
  )


# ------------------------------------------------------------
# 8.4 BunisHSPC
# Row names are Ensembl IDs.
# Use the Symbol annotation to identify mitochondrial genes.
# ------------------------------------------------------------

mt_bunis_index <-
  !is.na(rowData(BunisHSPC)$Symbol) &
  grepl(
    "^MT-",
    rowData(BunisHSPC)$Symbol
  )


mt_bunis <- rownames(
  BunisHSPC_seurat
)[mt_bunis_index]


length(mt_bunis)

head(
  mt_bunis,
  20
)


BunisHSPC_seurat[["percent.mt"]] <-
  PercentageFeatureSet(
    BunisHSPC_seurat,
    features = mt_bunis,
    assay = "RNA"
  )


# ============================================================
# 9. Check QC distributions before filtering
# ============================================================

summary(
  ZilionisLung_seurat$nFeature_RNA
)

summary(
  ZilionisLung_seurat$nCount_RNA
)

summary(
  ZilionisLung_seurat$percent.mt
)


summary(
  BacherTCell_seurat$nFeature_RNA
)

summary(
  BacherTCell_seurat$nCount_RNA
)

summary(
  BacherTCell_seurat$percent.mt
)


summary(
  ZeiselBrain_seurat$nFeature_RNA
)

summary(
  ZeiselBrain_seurat$nCount_RNA
)

summary(
  ZeiselBrain_seurat$percent.mt
)


summary(
  BunisHSPC_seurat$nFeature_RNA
)

summary(
  BunisHSPC_seurat$nCount_RNA
)

summary(
  BunisHSPC_seurat$percent.mt
)


# ============================================================
# 10. Optional QC diagnostic
# Check how many cells fail each individual threshold
# ============================================================

check_qc_removal <- function(seu, dataset_name) {
  
  data.frame(
    Dataset = dataset_name,
    
    Total_cells = ncol(seu),
    
    Feature_le_200 =
      sum(
        seu$nFeature_RNA <= 200,
        na.rm = TRUE
      ),
    
    Feature_ge_5000 =
      sum(
        seu$nFeature_RNA >= 5000,
        na.rm = TRUE
      ),
    
    Count_ge_25000 =
      sum(
        seu$nCount_RNA >= 25000,
        na.rm = TRUE
      ),
    
    Mito_ge_20 =
      sum(
        seu$percent.mt >= 20,
        na.rm = TRUE
      ),
    
    Mito_NA =
      sum(
        is.na(seu$percent.mt)
      )
  )
}


qc_removal_summary <- rbind(
  
  check_qc_removal(
    ZilionisLung_seurat,
    "ZilionisLung"
  ),
  
  check_qc_removal(
    BacherTCell_seurat,
    "BacherTCell"
  ),
  
  check_qc_removal(
    ZeiselBrain_seurat,
    "ZeiselBrain"
  ),
  
  check_qc_removal(
    BunisHSPC_seurat,
    "BunisHSPC"
  )
)

print(
  qc_removal_summary
)


# ============================================================
# 11. Unified cell-level quality control
#
# Retain cells with:
# >200 detected genes
# <5000 detected genes
# <25000 total counts
# <20% mitochondrial transcripts
# ============================================================

ZilionisLung_seurat <- subset(
  ZilionisLung_seurat,
  subset =
    nFeature_RNA > 200 &
    nFeature_RNA < 5000 &
    nCount_RNA < 25000 &
    !is.na(percent.mt) &
    percent.mt < 20
)


BacherTCell_seurat <- subset(
  BacherTCell_seurat,
  subset =
    nFeature_RNA > 200 &
    nFeature_RNA < 5000 &
    nCount_RNA < 25000 &
    !is.na(percent.mt) &
    percent.mt < 20
)


ZeiselBrain_seurat <- subset(
  ZeiselBrain_seurat,
  subset =
    nFeature_RNA > 200 &
    nFeature_RNA < 5000 &
    nCount_RNA < 25000 &
    !is.na(percent.mt) &
    percent.mt < 20
)


BunisHSPC_seurat <- subset(
  BunisHSPC_seurat,
  subset =
    nFeature_RNA > 200 &
    nFeature_RNA < 5000 &
    nCount_RNA < 25000 &
    !is.na(percent.mt) &
    percent.mt < 20
)


# ============================================================
# 12. Retain cells with valid reference annotations
#
# These labels will be used as ground-truth cell types
# in downstream benchmark evaluation.
# ============================================================


# ------------------------------------------------------------
# ZilionisLung
# Remove missing labels and the unassigned "ND" category
# ------------------------------------------------------------

keep_cells <- colnames(
  ZilionisLung_seurat
)[
  !is.na(
    ZilionisLung_seurat$Major.cell.type
  ) &
    as.character(
      ZilionisLung_seurat$Major.cell.type
    ) != "ND"
]

ZilionisLung_seurat <- subset(
  ZilionisLung_seurat,
  cells = keep_cells
)


# ------------------------------------------------------------
# BacherTCell
# ------------------------------------------------------------

keep_cells <- colnames(
  BacherTCell_seurat
)[
  !is.na(
    BacherTCell_seurat$new_cluster_names
  )
]

BacherTCell_seurat <- subset(
  BacherTCell_seurat,
  cells = keep_cells
)


# ------------------------------------------------------------
# ZeiselBrain
# ------------------------------------------------------------

keep_cells <- colnames(
  ZeiselBrain_seurat
)[
  !is.na(
    ZeiselBrain_seurat$level1class
  )
]

ZeiselBrain_seurat <- subset(
  ZeiselBrain_seurat,
  cells = keep_cells
)


# ------------------------------------------------------------
# BunisHSPC
# ------------------------------------------------------------

keep_cells <- colnames(
  BunisHSPC_seurat
)[
  !is.na(
    BunisHSPC_seurat$labels
  )
]

BunisHSPC_seurat <- subset(
  BunisHSPC_seurat,
  cells = keep_cells
)


# ============================================================
# 13. Dimensions after cell QC and annotation filtering
# ============================================================

dim_after_cell_QC <- data.frame(
  Dataset = c(
    "ZilionisLung",
    "BacherTCell",
    "ZeiselBrain",
    "BunisHSPC"
  ),
  
  Genes = c(
    nrow(ZilionisLung_seurat),
    nrow(BacherTCell_seurat),
    nrow(ZeiselBrain_seurat),
    nrow(BunisHSPC_seurat)
  ),
  
  Cells = c(
    ncol(ZilionisLung_seurat),
    ncol(BacherTCell_seurat),
    ncol(ZeiselBrain_seurat),
    ncol(BunisHSPC_seurat)
  )
)

print(
  dim_after_cell_QC
)


# ============================================================
# 14. Gene-level filtering
#
# Retain genes expressed in at least 3 cells
# ============================================================

gene_filter <- function(seu) {
  
  counts <- GetAssayData(
    seu,
    assay = "RNA",
    layer = "counts"
  )
  
  keep_genes <-
    Matrix::rowSums(
      counts > 0
    ) >= 3
  
  seu <- subset(
    seu,
    features = rownames(
      counts
    )[keep_genes]
  )
  
  return(seu)
}


file <- list(
  ZilionisLung_seurat,
  BacherTCell_seurat,
  ZeiselBrain_seurat,
  BunisHSPC_seurat
)


file <- lapply(
  file,
  gene_filter
)


ZilionisLung_seurat <- file[[1]]
BacherTCell_seurat   <- file[[2]]
ZeiselBrain_seurat   <- file[[3]]
BunisHSPC_seurat     <- file[[4]]


# ============================================================
# 15. Recalculate QC metrics after gene filtering
# ============================================================

ZilionisLung_seurat <- add_qc_metrics(
  ZilionisLung_seurat
)

BacherTCell_seurat <- add_qc_metrics(
  BacherTCell_seurat
)

ZeiselBrain_seurat <- add_qc_metrics(
  ZeiselBrain_seurat
)

BunisHSPC_seurat <- add_qc_metrics(
  BunisHSPC_seurat
)


# ============================================================
# 16. Final dimensions
# ============================================================

dim_after <- data.frame(
  Dataset = c(
    "ZilionisLung",
    "BacherTCell",
    "ZeiselBrain",
    "BunisHSPC"
  ),
  
  Genes = c(
    nrow(ZilionisLung_seurat),
    nrow(BacherTCell_seurat),
    nrow(ZeiselBrain_seurat),
    nrow(BunisHSPC_seurat)
  ),
  
  Cells = c(
    ncol(ZilionisLung_seurat),
    ncol(BacherTCell_seurat),
    ncol(ZeiselBrain_seurat),
    ncol(BunisHSPC_seurat)
  )
)

print(
  dim_after
)


# ============================================================
# 17. Compare dimensions before and after preprocessing
# ============================================================

dimension_summary <- data.frame(
  Dataset = dim_before$Dataset,
  
  Genes_before =
    dim_before$Genes,
  
  Cells_before =
    dim_before$Cells,
  
  Genes_after =
    dim_after$Genes,
  
  Cells_after =
    dim_after$Cells
)

print(
  dimension_summary
)


# ============================================================
# 18. Check final reference cell-type annotations
# ============================================================

table(
  ZilionisLung_seurat$Major.cell.type,
  useNA = "ifany"
)

table(
  BacherTCell_seurat$new_cluster_names,
  useNA = "ifany"
)

table(
  ZeiselBrain_seurat$level1class,
  useNA = "ifany"
)

table(
  BunisHSPC_seurat$labels,
  useNA = "ifany"
)


# ============================================================
# 19. Count final cell types
# ============================================================

length(
  unique(
    ZilionisLung_seurat$Major.cell.type
  )
)

length(
  unique(
    BacherTCell_seurat$new_cluster_names
  )
)

length(
  unique(
    ZeiselBrain_seurat$level1class
  )
)

length(
  unique(
    BunisHSPC_seurat$labels
  )
)


# ============================================================
# 20. Final checks
# ============================================================

dim(
  ZilionisLung_seurat
)

dim(
  BacherTCell_seurat
)

dim(
  ZeiselBrain_seurat
)

dim(
  BunisHSPC_seurat
)


DefaultAssay(
  ZilionisLung_seurat
)

DefaultAssay(
  BacherTCell_seurat
)

DefaultAssay(
  ZeiselBrain_seurat
)

DefaultAssay(
  BunisHSPC_seurat
)


# ============================================================
# Optional: save final objects
# ============================================================
# 
# saveRDS(
#   ZilionisLung_seurat,
#   "ZilionisLung_seurat.rds"
# )
# 
# saveRDS(
#   BacherTCell_seurat,
#   "BacherTCell_seurat.rds"
# )
# 
# saveRDS(
#   ZeiselBrain_seurat,
#   "ZeiselBrain_seurat.rds"
# )
# 
# saveRDS(
#   BunisHSPC_seurat,
#   "BunisHSPC_seurat.rds"
# )

library(Seurat)
library(anndataR)

# ============================================================
# Output directory
# ============================================================

output_dir <- "/home/stat-clf/chen_84/data/new_real_data_R"

dir.create(
  output_dir,
  recursive = TRUE,
  showWarnings = FALSE
)


# ============================================================
# Function: Seurat -> H5AD
#
# RNA counts -> AnnData.X
# Cell metadata -> AnnData.obs
# ============================================================

write_seurat_h5ad <- function(
    seu,
    file_name
) {
  
  output_file <- file.path(
    output_dir,
    file_name
  )
  
  anndataR::write_h5ad(
    object = seu,
    path = output_file,
    
    # Put the raw count layer into AnnData.X
    assay_name = "RNA",
    x_mapping = "counts",
    
    # Do not duplicate counts into AnnData.layers
    layers_mapping = FALSE,
    
    # Preserve cell metadata
    obs_mapping = TRUE,
    
    # Preserve gene metadata if available
    var_mapping = TRUE,
    
    compression = "gzip",
    mode = "w"
  )
  
  cat(
    "\nSaved:",
    output_file,
    "\n"
  )
}

# write_seurat_h5ad(
#   ZilionisLung_seurat,
#   "ZilionisLung_seurat.h5ad"
# )
# 
# write_seurat_h5ad(
#   BacherTCell_seurat,
#   "BacherTCell_seurat.h5ad"
# )
# 
# write_seurat_h5ad(
#   ZeiselBrain_seurat,
#   "ZeiselBrain_seurat.h5ad"
# )
# 
# write_seurat_h5ad(
#   BunisHSPC_seurat,
#   "BunisHSPC_seurat.h5ad"
# )

