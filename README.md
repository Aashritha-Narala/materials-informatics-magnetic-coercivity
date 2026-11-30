# Materials Informatics: Coercivity Modeling in HPT-Processed Magnets

**MSE 723 Materials Informatics | NC State University | Educational portfolio project**

This is a public-safe demonstration of a machine-learning workflow motivated by permanent-magnet coercivity and high-pressure torsion (HPT)/severe plastic deformation (SPD). The repository includes **no unpublished laboratory measurements**, row-level experimental records, source-extracted data, publisher PDFs, or metrics generated using private research data.

## Research question
How might composition, processing conditions, and microstructural descriptors help predict coercivity in HPT/SPD permanent magnets, and how should such models be evaluated across different studies?

## Methods
- Materials-family and processing descriptors
- Source-group-disjoint training and validation to limit study-specific data leakage
- Random Forest regression and Support Vector Regression
- Training-only preprocessing, mean-baseline comparison, MAE, and R²
- Critical interpretation of generalization and missing microstructural descriptors

## Run the self-contained example
```bash
pip install -r requirements.txt
python src/public_demo.py
```

The example generates **entirely synthetic data** with arbitrary target values. It demonstrates the workflow only; it is not an experimental coercivity dataset or scientifically validated prediction benchmark.

## Research-data policy
The actual MSE 723 coursework dataset, unpublished laboratory records, research-derived model results, and publisher PDFs are **not distributed** in this repository. Permission to use unpublished data for coursework does not grant public redistribution rights.

## Scientific relevance
Processing settings alone do not fully describe magnet microstructure. Descriptors such as grain size, crystallographic texture, phase fractions, amorphous content, and magnetic coupling may be important in materials-property modeling.

## Status
Educational portfolio and reproducible synthetic-code example. **Not** a peer-reviewed paper, deployable predictive model, or release of the underlying research dataset.
