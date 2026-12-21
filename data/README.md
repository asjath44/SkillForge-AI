# Data card
**Dataset:** IBM HR Analytics Employee Attrition & Performance — **fictional data created by IBM data scientists**, not real employees. 1,470 rows, attrition prevalence 16.1%.
**Source:** IBM GitHub repo `IBM/employee-attrition-aif360`, file `data/emp_attrition.csv` (download script included; raw file kept in gitignored `storage/`, 50-row sample committed).
**Licence:** Open Database License (ODbL) for the database + Database Contents License (DbCL), per IBM repo README; originally via Kaggle (Pavan Subhash). Attribute IBM/Kaggle as above.
**Use here:** benchmark for method only. No claim about any real company, country, or workforce.
**Excluded from model:** Gender, Age, MaritalStatus (audit only), EmployeeNumber (ID), EmployeeCount/Over18/StandardHours (constant).
**Known limits:** fictional, small (237 leavers), no time dimension (cannot do temporal validation), satisfaction scores would need careful consent/collection in real use, proxy variables (income, role, tenure) can still carry bias.
