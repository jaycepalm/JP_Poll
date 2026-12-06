# The JP Poll: The Objective CFP Playoff Picture


![](images/playoff_picture.png)

## Introduction

Two teams finish 10–2. One played a powerhouse and lost by 24. The other
played a weaker schedule but beat the toughest opponent it faced. Cover
up the conference logos and erase last week’s rankings. Who gets your
vote?

The JP Poll has exactly zero voters, in fact its not really a poll at
all. I trained an XGBoost model on historical College Football Playoff
(CFP) Selection Committee rankings to learn which résumés the committee
has rewarded. When it ranks teams for a given week, it sees their
records, the strength of their wins, and how efficiently they played on
both sides of the ball. Conference affiliation and previous CFP rankings
are excluded from the predictors.

I use a CFP poll held out of training to see where the model and the
committee agree. The disagreements are the interesting part. A higher JP
ranking makes a case that a team has earned more credit, even if the
committee ultimately sees it differently. That’s the question behind the
project: Given what the committee has rewarded in the past, what would a
fair Top 25 look like this week?

## Methods

I used XGBoost and 48 features to generate a weekly score for each team,
which I call the jp_score. To train the model, I converted historical
CFP rankings into points. The committee’s No. 1 team received 25 points,
No. 2 received 24, and so on down to 1 point for No. 25. Unranked teams
received zero. I grouped teams by poll week so the model learned which
of two teams the committee ranked higher based on their résumés at that
point in the season.

All modeling is done in [`main.ipynb`](main.ipynb), which merges the
weekly team data with CFP rankings, trains the XGBoost model and saves
the projected top 12 and feature importance scores to `data/output`. I
used 200 trees during development to keep training fast while I tested
changes to the code. For the final version, I manually increased that
setting to 10,000 trees.

For the final forecast, I created a new column which assined a rank to
each team sorted by their jp_score. To build the projected playoff
field, I guaranteed one spot to the Group of Six (G6) team with the
highest jp_score. If that team earned a top-12 ranking, it kept its
seed. Otherwise, it entered the field at No. 12, with the top 11 teams
keeping their places.

## Data

### Weekly Team data

This dataset is an aggregation of cfbfastR play-by-play and game data
from the 2024–2026 regular seasons. Each row is one FBS team in one
week, summarizing its season through that week. It includes record and
scoring margin, recent form, and offensive and defensive efficieKncy,
such as EPA per play, success rate, explosive plays and points per
scoring opportunity.

It also includes two measures worth explaining. Elo is my own power
rating, which moves up with wins and down with losses, more so for
upsets and bigger margins (capped at 28). Strength of schedule is the
average chance the 25th-best team would lose each game a team has
played, so higher means tougher. For the model, I replaced it with two
related measures: strength of record adds up the difficulty of every
game played and subtracts losses, while strength of wins adds up the
difficulty of only the games won.

``` python
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
pwd = Path.cwd()

weekly = pd.read_csv(pwd / "data" / "input" / "cfp_team_weekly.csv")
weekly.info()
```

    <class 'pandas.DataFrame'>
    RangeIndex: 6251 entries, 0 to 6250
    Data columns (total 52 columns):
     #   Column                    Non-Null Count  Dtype  
    ---  ------                    --------------  -----  
     0   year                      6251 non-null   int64  
     1   week                      6251 non-null   int64  
     2   team                      6251 non-null   str    
     3   games_this_week           6251 non-null   int64  
     4   games_played              6251 non-null   int64  
     5   wins                      6251 non-null   int64  
     6   losses                    6251 non-null   int64  
     7   win_pct                   6251 non-null   float64
     8   sos                       6251 non-null   float64
     9   sos_games                 6251 non-null   int64  
     10  sos_wins                  5973 non-null   float64
     11  quality_wins              6251 non-null   int64  
     12  avg_margin                6251 non-null   float64
     13  avg_capped_margin         6251 non-null   float64
     14  last5_win_pct             6251 non-null   float64
     15  elo                       6251 non-null   float64
     16  off_epa_per_play          6251 non-null   float64
     17  off_pass_epa              6251 non-null   float64
     18  off_rush_epa              6251 non-null   float64
     19  off_success_rate          6251 non-null   float64
     20  off_yards_per_play        6251 non-null   float64
     21  off_explosive_rate        6251 non-null   float64
     22  off_stuff_rate            6251 non-null   float64
     23  off_sack_rate             6251 non-null   float64
     24  off_third_down_success    6251 non-null   float64
     25  off_pts_per_opp           6248 non-null   float64
     26  off_plays_per_game        6251 non-null   float64
     27  off_giveaways_per_game    6251 non-null   float64
     28  off_pbp_games             6251 non-null   int64  
     29  def_epa_per_play          6251 non-null   float64
     30  def_pass_epa              6251 non-null   float64
     31  def_rush_epa              6251 non-null   float64
     32  def_success_rate          6251 non-null   float64
     33  def_yards_per_play        6251 non-null   float64
     34  def_explosive_rate        6251 non-null   float64
     35  def_stuff_rate            6251 non-null   float64
     36  def_sack_rate             6251 non-null   float64
     37  def_third_down_success    6251 non-null   float64
     38  def_pts_per_opp           6243 non-null   float64
     39  def_plays_per_game        6251 non-null   float64
     40  def_takeaways_per_game    6251 non-null   float64
     41  def_pbp_games             6251 non-null   int64  
     42  net_epa_per_play          6251 non-null   float64
     43  net_success_rate          6251 non-null   float64
     44  turnover_margin_per_game  6251 non-null   float64
     45  off_epa_per_play_pctile   6251 non-null   float64
     46  off_pass_epa_pctile       6251 non-null   float64
     47  off_rush_epa_pctile       6251 non-null   float64
     48  def_epa_per_play_pctile   6251 non-null   float64
     49  def_pass_epa_pctile       6251 non-null   float64
     50  def_rush_epa_pctile       6251 non-null   float64
     51  net_epa_per_play_pctile   6251 non-null   float64
    dtypes: float64(41), int64(10), str(1)
    memory usage: 2.5 MB

### CFP Rankings data

To train and validate the model, I pulled CFP rankings from
CollegeFootballData (CFBD) using its free API. I merged them onto the
weekly data by year, week and team, and scored unranked teams as zero. I
also dropped weeks before the first rankings, so the data starts at week
10 for 2024 and 2025 and week 9 for 2026.

``` python
cfp_rankings = pd.read_csv(pwd / "data" / "input" / "CFP_rankings.csv")
cfp_rankings.info()
```

    <class 'pandas.DataFrame'>
    RangeIndex: 425 entries, 0 to 424
    Data columns (total 6 columns):
     #   Column       Non-Null Count  Dtype
    ---  ------       --------------  -----
     0   year         425 non-null    int64
     1   week         425 non-null    int64
     2   team         425 non-null    str  
     3   cfp_rank     425 non-null    int64
     4   season_type  425 non-null    str  
     5   api_week     425 non-null    int64
    dtypes: int64(4), str(2)
    memory usage: 26.1 KB

### Conference data

I found a small but accurate conference dataset updated to 2026 online.
The team column matches with the team column of the weekly dataset so I
performed an inner join on the team column to connect the data. I waited
till the end of the project to add in conference data to ensure no
conference bias was reflected through the model.

``` python
conference_data = pd.read_csv(pwd / "data" / "input" / "conferences_2026.csv")
conference_data.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | year | team      | conference    |
|-----|------|-----------|---------------|
| 0   | 2026 | Air Force | Mountain West |
| 1   | 2026 | Akron     | Mid-American  |
| 2   | 2026 | Alabama   | SEC           |
| 3   | 2026 | App State | Sun Belt      |
| 4   | 2026 | Arizona   | Big 12        |

</div>

## Results

### JP Poll Top 12

Georgia and Utah lead the projected field, and Notre Dame moves up to
No. 3 after Texas’s loss, edging the Longhorns by less than a tenth of a
jp_score point. The model isn’t simply counting wins: three-loss Texas
holds No. 4, ahead of 12–1 Wake Forest, suggesting it values who a team
played and beat, not just its record. Wake Forest still passes Miami
(11–2) after a close win, which is consistent with the committe
historically emphasising head-to-head games. Indiana secures a playoff
spot after some midseason doubt. Boise State is the long-run favorite
for the Group of Six bid, which puts it at No. 12 by rule rather than by
score. No, UTSA and New Mexico weren’t cheated out of the G6 bid. Both
had weaker strength of wins, a variable highly valued by the CFP
committee.

``` python
top12 = pd.read_csv(pwd / "data" / "output" / "top12.csv")
top12
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | team | predicted_rank | cfp_rank | jp_score | wins | losses | year | conference |
|----|----|----|----|----|----|----|----|----|
| 0 | Georgia | 1.0 | NaN | 24.513256 | 12 | 1 | 2026 | SEC |
| 1 | Utah | 2.0 | NaN | 22.840425 | 13 | 0 | 2026 | Big 12 |
| 2 | Notre Dame | 3.0 | NaN | 16.719640 | 11 | 1 | 2026 | FBS Independents |
| 3 | Texas | 4.0 | NaN | 16.651316 | 10 | 3 | 2026 | SEC |
| 4 | Tennessee | 5.0 | NaN | 14.612869 | 10 | 2 | 2026 | SEC |
| 5 | Wake Forest | 6.0 | NaN | 12.349674 | 12 | 1 | 2026 | ACC |
| 6 | Miami | 7.0 | NaN | 11.853677 | 11 | 2 | 2026 | ACC |
| 7 | BYU | 8.0 | NaN | 10.234527 | 10 | 2 | 2026 | Big 12 |
| 8 | Texas Tech | 9.0 | NaN | 7.504094 | 11 | 2 | 2026 | Big 12 |
| 9 | Iowa | 10.0 | NaN | 7.481928 | 10 | 2 | 2026 | Big Ten |
| 10 | Indiana | 11.0 | NaN | 6.010769 | 10 | 2 | 2026 | Big Ten |
| 11 | Boise State | 12.0 | NaN | -11.043202 | 11 | 2 | 2026 | Pac-12 |

</div>

### Most Important Features

The model relies most on a team’s resume: strength of record is the top
variable, and losses, wins and win percentage fill out the top four.
Scoring margin and Elo come next, and efficiency stats like passing EPA
and success rate play a smaller supporting role. In short, the
committee’s rankings, as the model learned them, are driven mainly by
record and schedule.

``` python
importance_df = pd.read_csv(pwd / "data" / "output" / "feature_importance.csv")
importance_df = importance_df.head(10)

plt.figure(figsize=(9, 6))
plt.barh(importance_df["feature"], importance_df["importance"])
plt.title("Top 10 Features by importance - 2026 JP Poll")
plt.xlabel("Average effect on jp_score")
plt.savefig(pwd / "images" / "feature_importance.png", dpi=200, bbox_inches="tight")
plt.show()
```

![](readme_files/figure-commonmark/cell-6-output-1.png)

![](images/feature_importance.png)
