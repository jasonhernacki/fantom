# FANTOM
FANTOM (Foundation Attention Network for Transaction-Ordered Modeling) is an exploratory project I took on to get comfortable with the tools used for building/designing Foundation Models in the transaction/fraud space and to design a useful toolkit/set of functionality for optimizing a real-world solution. The data in the notebook is synthetic for infra instantiation purposes and the focus of this project was on exploring various functionalities rather than the technicalities of proper data preparation, evaluation and pipeline instantiation. 

MD files were written by me including explanatory ones, the code is primarily written by claude however was significantly reworked (especially in regards to structure and readability). It's not perfect and a work in progress however the main concepts are all there and reviewed. 

Fantom is made up of 3 primary pieces; as this is a work in progress, current only fantom_base is in sufficient state for public sharing.
- `fantom_base`: A causal attention decoder with various inpute representations, context injection and routed multi-loss with gradient monitoring

- `fantom_parent`: an extention to parent id level, adding representations and bias terms for sub-identity learning within

- `fantom_graph`: after a base or parent model is instantiated, either alongside or built partly on top of the reccurent representation, graph convolutions are considered for gathering information the prior two representations are insufficient at handling

Further information on mindsets and future of parent/graph can be found in FANTOM.md

## Performance evaluation

### Kaggle IEEE
A poor match for this style of model however it validates capacity to perform on held-out data (leakage validation)
| Model | Private leaderboard (ROC-AUC)| 
|---|---|
| FANTOM | 0.895 |
| 1st place (Boosted ensemble) | 0.946 |

https://www.kaggle.com/competitions/ieee-fraud-detection/overview
### IBM TabFormer / Intel reference kit setup
Train before 2018, validation 2018, test after 2018 on rows whose card and merchant appear before 2018 (1,904,167 rows, 2,042 fraud).

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| **FANTOM_PARENT** | **0.976 ± 0.016** | 0.9998 ± 0.0003 |
| FANTOM | 0.953 ± 0.012 | 0.9998 ± 0.0002 |
| FANTOM, fraud loss only | 0.848 ± 0.016 | 0.9990 ± 0.0002 |
| Reference boosted tree | 0.860 | 0.9992 |
| XGBoost on edge features (Intel) | 0.88 | – |
| XGBoost with GNN features (Intel) | 0.94 | – |

https://github.com/intel/credit-card-fraud-detection


## Where to start
A quick skim through fantom_base/02training.ipynb starting with the setting dictionaries and results gives the best initial picture at what is built/available. There are so many design choices to be made to fit a specific problem however this should give a good starting baseline after tweaking input data, settings and sampling techniques. (data not included)

As this was created independently any feedback is much appreciated!
Email: jasonhernacki@gmail.com
