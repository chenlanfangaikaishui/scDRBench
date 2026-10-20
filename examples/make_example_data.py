"""Create a small workflow fixture, not a replacement for the Splat study data."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy import sparse
from anndata import AnnData

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/example/Cells_160.h5ad'))
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite: {args.output}')
    rng = np.random.default_rng(2025)
    labels = np.repeat(['A','B','C','D'],40)
    rates = rng.gamma(2.0,1.5,size=300)
    counts = rng.poisson(rates,size=(160,300)).astype(np.float32)
    for i,label in enumerate(['A','B','C','D']):
        counts[labels==label,i*25:(i+1)*25] += rng.poisson(4.0,size=(40,25))
    adata = AnnData(X=sparse.csr_matrix(counts),
        obs=pd.DataFrame({'Group':pd.Categorical(labels)},index=[f'cell_{i}' for i in range(160)]),
        var=pd.DataFrame(index=[f'gene_{i}' for i in range(300)]))
    adata.layers['counts'] = adata.X.copy()
    adata.uns['example_provenance'] = 'Poisson workflow fixture; not manuscript Splat data.'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    adata.write_h5ad(args.output)
    print(args.output)

if __name__ == '__main__':
    main()
