# Ops exam summary

Passages: 96. Mean 4-gram repeat rate in generated text: 0.000 (per operation: {'calculate': 0.0, 'recall': 0.0, 'explain': 0.0, 'plan': 0.0}).

## L14

**Operation, held-out subject** (chance 0.250). Cross template is primary; same template shows what the instruction wording adds.

| method | cross template | same template |
|---|---:|---:|
| slow | 0.907 | 0.918 |
| fast | 0.842 | 0.819 |
| mean | 0.958 | 0.958 |
| words | 0.765 | 0.860 |
| prompt_words | 0.583 | 1.000 |

**Subject, held-out operation** (chance 0.167). Cross template is primary; same template shows what the instruction wording adds.

| method | cross template | same template |
|---|---:|---:|
| slow | 0.350 | 0.532 |
| fast | 0.260 | 0.315 |
| mean | 0.458 | 0.625 |
| words | 0.348 | 0.426 |
| prompt_words | 0.417 | 0.708 |

**Which opening wrote this?** (48 openings, chance 0.021). Where do the errors go?

| method | accuracy | same operation, other wording | same operation, same wording | same subject | same subject and operation | neither |
|---|---:|---:|---:|---:|---:|---:|
| random errors | – | 0.106 | 0.106 | 0.128 | 0.021 | 0.638 |
| slow | 0.552 | 0.190 | 0.501 | 0.090 | 0.058 | 0.161 |
| fast | 0.370 | 0.210 | 0.422 | 0.091 | 0.071 | 0.206 |
| words | 0.640 | 0.243 | 0.397 | 0.069 | 0.133 | 0.157 |

**Slow directions** (fit on seed 0, autocorrelation on seed 1):

| lag | top-8 test autocorr | random p95 | top variance PCs |
|---:|---|---:|---|
| 1 | 0.97, 0.95, 0.93, 0.90, 0.90, 0.91, 0.88, 0.84 | 0.47 | 0.90, 0.51, 0.84, 0.33, 0.42, 0.17, 0.76, 0.61 |
| 4 | 0.95, 0.91, 0.87, 0.79, 0.81, 0.81, 0.72, 0.75 | 0.25 | 0.82, 0.14, 0.70, 0.02, 0.36, 0.04, 0.62, 0.31 |
| 16 | 0.92, 0.87, 0.77, 0.62, 0.61, 0.53, 0.67, 0.46 | 0.18 | 0.77, 0.06, 0.60, 0.02, 0.24, 0.04, 0.50, 0.22 |

| # | autocorr | η² operation | η² subject | η² template | η² passage | + words | − words |
|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 0.92 | 0.75 | 0.01 | 0.00 | 0.89 | units equivalent total represents revenue votes | feeling hardly myself almost suddenly felt |
| 1 | 0.87 | 0.52 | 0.03 | 0.04 | 0.83 | angry threw terrible slowly seconds grew | requirements planning essential equipment relevant ensure |
| 2 | 0.77 | 0.55 | 0.01 | 0.00 | 0.72 | tickets nights weekend days hours meetings | motion force forces object relative influence |
| 3 | 0.62 | 0.05 | 0.12 | 0.03 | 0.49 | bike chinese lake dna iphone highway | players player played plays playing play |
| 4 | 0.61 | 0.04 | 0.19 | 0.01 | 0.54 | mystery ancient romantic emotional stress childhood | penalty officials player illegal team soccer |
| 5 | 0.53 | 0.06 | 0.06 | 0.00 | 0.40 | wheel gear bike motion riding parking | society communities sentence fail criticism academic |
| 6 | 0.67 | 0.06 | 0.07 | 0.00 | 0.50 | occur increases producing rooms additional storage | mile someone brother myself hill confused |
| 7 | 0.46 | 0.00 | 0.09 | 0.03 | 0.41 | mile journey africa forward miles adventure | temperature heat sugar kitchen cook milk |

## L21

**Operation, held-out subject** (chance 0.250). Cross template is primary; same template shows what the instruction wording adds.

| method | cross template | same template |
|---|---:|---:|
| slow | 0.929 | 0.924 |
| fast | 0.862 | 0.840 |
| mean | 0.958 | 0.938 |
| words | 0.765 | 0.860 |
| prompt_words | 0.583 | 1.000 |

**Subject, held-out operation** (chance 0.167). Cross template is primary; same template shows what the instruction wording adds.

| method | cross template | same template |
|---|---:|---:|
| slow | 0.707 | 0.786 |
| fast | 0.524 | 0.623 |
| mean | 0.750 | 0.875 |
| words | 0.348 | 0.426 |
| prompt_words | 0.417 | 0.708 |

**Which opening wrote this?** (48 openings, chance 0.021). Where do the errors go?

| method | accuracy | same operation, other wording | same operation, same wording | same subject | same subject and operation | neither |
|---|---:|---:|---:|---:|---:|---:|
| random errors | – | 0.106 | 0.106 | 0.128 | 0.021 | 0.638 |
| slow | 0.701 | 0.206 | 0.399 | 0.204 | 0.111 | 0.080 |
| fast | 0.522 | 0.215 | 0.360 | 0.153 | 0.107 | 0.165 |
| words | 0.640 | 0.243 | 0.397 | 0.069 | 0.133 | 0.157 |

**Slow directions** (fit on seed 0, autocorrelation on seed 1):

| lag | top-8 test autocorr | random p95 | top variance PCs |
|---:|---|---:|---|
| 1 | 0.97, 0.95, 0.94, 0.90, 0.89, 0.93, 0.90, 0.86 | 0.50 | 0.53, 0.80, 0.62, 0.03, 0.31, 0.69, 0.49, 0.66 |
| 4 | 0.94, 0.90, 0.87, 0.77, 0.79, 0.77, 0.78, 0.81 | 0.32 | 0.32, 0.60, 0.36, 0.01, 0.13, 0.61, 0.28, 0.47 |
| 16 | 0.91, 0.87, 0.80, 0.68, 0.73, 0.66, 0.63, 0.65 | 0.24 | 0.28, 0.58, 0.26, 0.03, 0.13, 0.59, 0.21, 0.33 |

| # | autocorr | η² operation | η² subject | η² template | η² passage | + words | − words |
|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 0.91 | 0.75 | 0.02 | 0.00 | 0.90 | feeling felt hardly suddenly almost especially | units total equivalent revenue represents votes |
| 1 | 0.87 | 0.53 | 0.04 | 0.04 | 0.82 | angry threw seconds grew terrible fought | planning ensure requirements essential equipment location |
| 2 | 0.80 | 0.46 | 0.04 | 0.00 | 0.76 | motion force forces object relative resulting | tickets nights rooms days weeks weekend |
| 3 | 0.68 | 0.03 | 0.14 | 0.00 | 0.60 | players played musical champions teams player | chinese breakfast doctor hospital lunch iphone |
| 4 | 0.73 | 0.06 | 0.18 | 0.04 | 0.68 | acid dna heat cooking process cook | football player players wheel motion corner |
| 5 | 0.66 | 0.08 | 0.21 | 0.03 | 0.66 | team stadium teams coach officials penalty | ancient tradition mystery romantic childhood rich |
| 6 | 0.63 | 0.17 | 0.19 | 0.00 | 0.59 | mile adventure roads map miles road | bowl balls heat ball kick bread |
| 7 | 0.65 | 0.01 | 0.31 | 0.00 | 0.63 | goals goal player defense defence offensive | apartment room guitar kitchen temperature rooms |

## final

**Operation, held-out subject** (chance 0.250). Cross template is primary; same template shows what the instruction wording adds.

| method | cross template | same template |
|---|---:|---:|
| slow | 0.919 | 0.871 |
| fast | 0.882 | 0.841 |
| mean | 0.917 | 0.896 |
| words | 0.765 | 0.860 |
| prompt_words | 0.583 | 1.000 |

**Subject, held-out operation** (chance 0.167). Cross template is primary; same template shows what the instruction wording adds.

| method | cross template | same template |
|---|---:|---:|
| slow | 0.809 | 0.840 |
| fast | 0.626 | 0.719 |
| mean | 0.792 | 0.854 |
| words | 0.348 | 0.426 |
| prompt_words | 0.417 | 0.708 |

**Which opening wrote this?** (48 openings, chance 0.021). Where do the errors go?

| method | accuracy | same operation, other wording | same operation, same wording | same subject | same subject and operation | neither |
|---|---:|---:|---:|---:|---:|---:|
| random errors | – | 0.106 | 0.106 | 0.128 | 0.021 | 0.638 |
| slow | 0.589 | 0.209 | 0.412 | 0.102 | 0.152 | 0.125 |
| fast | 0.400 | 0.213 | 0.295 | 0.132 | 0.100 | 0.259 |
| words | 0.640 | 0.243 | 0.397 | 0.069 | 0.133 | 0.157 |

**Slow directions** (fit on seed 0, autocorrelation on seed 1):

| lag | top-8 test autocorr | random p95 | top variance PCs |
|---:|---|---:|---|
| 1 | 0.97, 0.96, 0.94, 0.89, 0.89, 0.90, 0.93, 0.87 | 0.57 | 0.41, 0.43, 0.09, 0.90, 0.23, 0.65, 0.33, 0.56 |
| 4 | 0.94, 0.92, 0.88, 0.81, 0.79, 0.81, 0.77, 0.80 | 0.39 | 0.22, 0.31, 0.09, 0.84, 0.16, 0.57, 0.17, 0.42 |
| 16 | 0.90, 0.90, 0.79, 0.74, 0.70, 0.74, 0.67, 0.66 | 0.30 | 0.18, 0.23, 0.06, 0.80, 0.15, 0.53, 0.15, 0.38 |

| # | autocorr | η² operation | η² subject | η² template | η² passage | + words | − words |
|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 0.90 | 0.63 | 0.04 | 0.01 | 0.88 | suddenly hardly terrible seemed slowly pushed | units components revenue user includes equivalent |
| 1 | 0.90 | 0.56 | 0.05 | 0.03 | 0.87 | planning organization safety equipment essential organized | seconds dollars total percent pounds expressed |
| 2 | 0.79 | 0.42 | 0.01 | 0.01 | 0.74 | primarily object effects motion origin relative | tickets hours weeks minutes nights yeah |
| 3 | 0.74 | 0.05 | 0.37 | 0.00 | 0.71 | players player played playing play plays | breakfast chinese milk cooking cook meal |
| 4 | 0.70 | 0.02 | 0.20 | 0.02 | 0.67 | goals goal offensive scored scores begins | fixed wheel riding bike speed cable |
| 5 | 0.74 | 0.14 | 0.21 | 0.02 | 0.72 | heat cook temperature cooking bread kitchen | mile player miles tracks route north |
| 6 | 0.67 | 0.04 | 0.30 | 0.01 | 0.64 | penalty officials soccer illegal football team | musical music emotional songs listening romantic |
| 7 | 0.66 | 0.17 | 0.05 | 0.00 | 0.61 | ancient opposite ball tradition directly innocent | lesson emergency gear recommend training monday |
