# Event dates and sources

These links document the intervention dates configured in `configs/events.yaml`.
They support the event timing, not a causal interpretation of sentiment changes.

| Date | Intervention | Primary source |
|---|---|---|
| 2021-03-15 | AstraZeneca suspension wave; German suspension is the dated anchor | [Paul-Ehrlich-Institut](https://www.pei.de/DE/newsroom/hp-meldungen/2021/210315-voruebergehende-aussetzung-impfung-covid-19-impfstoff-astra-zeneca.html) |
| 2021-04-07 | EMA assessment of rare clotting events | [EMA assessment report](https://www.ema.europa.eu/en/documents/opinion-any-scientific-matter/use-vaxzevria-prevent-covid-19-article-53-procedure-final-assessment-report_en.pdf) |
| 2021-05-10 | Pfizer EUA expanded to ages 12–15 | [FDA bulletin](https://content.govdelivery.com/accounts/USFDA/bulletins/2d8857e) |
| 2021-06-23 | ACIP review of myocarditis and mRNA vaccines | [CDC MMWR](https://www.cdc.gov/mmwr/volumes/70/wr/mm7027e2.htm) |
| 2021-08-23 | FDA full approval of Comirnaty | [FDA announcement](https://www.fda.gov/news-events/press-announcements/fda-approves-first-covid-19-vaccine) |
| 2021-09-22 | Pfizer booster authorization for eligible groups | [FDA announcement](https://www.fda.gov/news-events/press-announcements/fda-authorizes-booster-dose-pfizer-biontech-covid-19-vaccine-certain-populations) |
| 2021-10-20 | Moderna booster authorization for eligible groups | [FDA bulletin](https://content.govdelivery.com/accounts/USFDA/bulletins/2f86a96) |
| 2021-10-29 | Pfizer EUA expanded to ages 5–11 | [FDA bulletin](https://content.govdelivery.com/accounts/USFDA/bulletins/2f9d0af) |

The March suspension wave had different dates in different countries; the model
uses one dated anchor rather than a universal European intervention date.
The [FDA meeting materials for October 14–15](https://www.fda.gov/advisory-committees/advisory-committee-calendar/vaccines-and-related-biological-products-advisory-committee-october-14-15-2021-meeting-announcement)
document the Moderna booster advisory discussion on October 14. Linking it to a
pattern identified after examining the sentiment data remains exploratory.
