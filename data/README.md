# Data files

The raw CSV is the exact Charging Record dataset from the source provided in the assignment PDF.

- [Google Drive source](https://drive.google.com/file/d/1PMxUeYp1djE5gxiaPpB2ae3meSQGbhwF/view?usp=sharing)
- `raw/charging_record.csv` contains 72,856 rows and 13 source columns.
- SHA-256: `D541259BED55E2A9BC3413756954E7A059B50F9C9031F1DFC6EC87CBF3AFD358`
- `processed/charging_sessions.csv` contains 72,826 cleaned sessions and EDA/time features.
- `processed/model_features.csv` contains the features and split labels actually used for supervised training, validation and testing, plus demand.

| Source column | Description |
|---|---|
| UserID | User identifier |
| ChargerID | Charger identifier |
| ChargerCompany | Original company code |
| Location | Location category |
| ChargerType | Original charger type code |
| StartDay, StartTime | Session start date and time |
| EndDay, EndTime | Session end date and time |
| StartDatetime, EndDatetime | Combined timestamps |
| Duration | Reported charging duration |
| Demand | Recorded session demand, source units |

The source does not specify a mapping of numeric type/company codes or the physical unit of demand. Training uses only historical records completed before the session start, and validation/test histories use the training reference. The high-demand label threshold is stored in `reports/metadata.json`.
