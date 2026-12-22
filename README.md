# COVID-19 vaccine sentiment on Twitter

Average sentiment about the Pfizer vaccine on Twitter fell from +0.37 in December 2020 to -0.04 by November 2021. This project asks how much of that fall comes from people changing their view and how much from different people tweeting. I labeled 16,853 sampled tweets with a language model (Qwen 2.5 7B, run locally with Ollama) and followed the same accounts over time. Accounts that kept tweeting became slightly more negative, by 0.05 to 0.10 depending on the periods compared. The gap between early accounts and different, later accounts is about three to five times as large.

Methods: LLM annotation with a human-labeled benchmark, change-point detection, bootstrap intervals, a within-account regression, interrupted time series, and ARMA forecasts with rolling evaluation. [Full report](https://q-vietle.github.io/projects/vaccine-sentiment/) · [Report in Vietnamese](reports/report.md)

## The decline

Up to 60 tweets per day were drawn at random and labeled positive, neutral or negative. Sentiment is the positive share minus the negative share.

<p align="center"><img src="reports/figures/sentiment.png" width="820" alt="Weekly sentiment of Pfizer and Moderna tweets. Both fall during 2021"></p>

Moderna shows a similar fall. For Pfizer, change-point detection places the largest break on July 28, 2021, with a drop of 0.19.

## Fewer tweets about one's own shot

Early in 2021 many tweets came from people pleased about their own vaccination, and those tweets had to become rarer. Their share falls from 17% in January to 5% in November.

<p align="center"><img src="reports/figures/own_shot.png" width="760" alt="Mean label by month for tweets about the author's own shot and for all other tweets. The other tweets fall from 0.31 to minus 0.13"></p>

A Kitagawa decomposition attributes only 11% of the change between December to March and August to November to this shift. All other tweets fell from +0.23 to -0.06 over the same periods, which leads to the question of who wrote them.

## Same accounts and different accounts

Of 7,750 accounts seen in December to March or August to November, 261 appear in both periods. The choice of periods is arbitrary, so I repeated the comparison with two wider ones.

<p align="center"><img src="reports/figures/accounts.png" width="760" alt="Change in mean sentiment with 95 percent intervals for three choices of the periods. Returning accounts change by minus 0.05 to minus 0.10, different accounts by minus 0.23 to minus 0.34"></p>

| Periods compared | Same accounts (95% interval) | Different accounts (95% interval) |
|---|---:|---:|
| Dec to Mar, Aug to Nov | -0.08 (-0.17 to 0.00) | -0.34 (-0.38 to -0.31) |
| Dec to Apr, Jul to Nov | -0.10 (-0.17 to -0.03) | -0.29 (-0.32 to -0.26) |
| Dec to May, Jun to Nov | -0.05 (-0.11 to 0.00) | -0.23 (-0.26 to -0.20) |

The change within accounts is negative in all three rows, and two of the intervals just reach zero. A regression with one intercept per account avoids the choice of periods and uses all 1,748 accounts with sampled tweets on more than one day. It gives a change of -0.09 over the full period (-0.17 to 0.00), against -0.46 for the trend over all tweets.

Returning accounts also started lower, at 0.15 against 0.33 for accounts seen only early. The more positive accounts were the ones that stopped appearing. Accounts are matched by creation time because display names can change. Matching by display name gives [similar results](reports/data/account_checks.csv).

## News events

An interrupted time series model with autocorrelated errors estimates a level shift at three dates:

<p align="center"><img src="reports/figures/events.png" width="740" alt="Estimated shifts at three events with 95 percent intervals. All intervals include zero and reach about 0.1 in either direction"></p>

I could not detect a shift at any of them, and shifts of about 0.1 in either direction cannot be ruled out. Two other Pfizer events were skipped because the model needs five observed days in the week on each side. Authorization for ages 12 to 15 (May 10) follows a gap in the data, and ages 5 to 11 (October 29) has four observed days in the week before. Relative to Moderna, full approval shows a shift of +0.11 (0.02 to 0.20). Moving the date by one to three weeks still gives 0.05 to 0.09, so the shift cannot be tied to the approval itself.

## Limitations

The labels come from a model that agrees with human labels on 68% of 300 general tweets and recognizes 45% of the neutral ones. No vaccine tweets have been labeled by hand. If the model misreads late tweets more often than early ones, every change reported here is affected. Hand-labeling 200 early and 200 late tweets would show whether that happens.

Daily sampling misses some returning accounts, and Twitter users do not represent the public.

A seven-day forecast (trend with ARMA errors) has a mean absolute scaled error of 0.84 for Pfizer against 1.14 for the best simple baseline, on 26 days that were also used to choose the model. For Moderna it scores 1.16 against 1.18 for the historical mean, which is no real gain.

## Reproduce

Python 3.10 or later. The raw tweets ([Kaggle, G. Preda](https://www.kaggle.com/datasets/gpreda/all-covid19-vaccines-tweets)) are not in this repository. The statistical results run from the shareable tables in [`reports/data/`](reports/data/README.md), which hold no text and no account identifiers.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/reproduce.py             # change points, events, forecasts; several minutes
python scripts/make_readme_figures.py   # figures above and reports/readme_numbers.csv
```

The [development guide](docs/development.md) describes the pipeline stages, the annotation run with Ollama, and an offline demo. [Methodology](docs/methodology.md) · [Event sources](docs/event-sources.md)
