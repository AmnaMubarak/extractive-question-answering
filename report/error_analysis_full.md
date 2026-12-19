# Error analysis (DistilBERT, overlapping windows)

Incorrect answers on the official SQuAD 1.1 development set.

## Scores by answer type

- single-word: n=1468, Exact Match=74.5, F1=81.3
- multi-word: n=3179, Exact Match=69.3, F1=82.5
- name: n=2428, Exact Match=84.3, F1=88.8
- number: n=1105, Exact Match=78.2, F1=86.8
- date: n=1007, Exact Match=90.1, F1=93.0
- other: n=1383, Exact Match=75.2, F1=83.6

### 1. date

- Question: Manning was the number one pick in which draft?
- Gold: 1998
- Predicted: 1998 NFL
- F1: 0.67
- Context: e #1 pick in their draft classes. Manning was the #1 selection of the 1998 NFL draft, while Newton was picked first in 2011. The matchup also pi
- Why: the model selected a different date span in the same paragraph.

### 2. date

- Question: How long was the Summer Theatre in operation?
- Gold: 1870 to 1939
- Predicted: from 1870 to 1939
- F1: 0.86
- Context: ód Saski (the Saxon Garden), the Summer Theatre was in operation from 1870 to 1939, and in the inter-war period, the theatre complex also included Momus
- Why: the model selected a different date span in the same paragraph.

### 3. date

- Question: When was the settlement which would become Warsaw established?
- Gold: 1300
- Predicted: about 1300
- F1: 0.67
- Context: Masovia, established this settlement, the modern-day Warsaw, in about 1300. In the beginning of the 14th century it became one of the seats of t
- Why: the model selected a different date span in the same paragraph.

### 4. number

- Question: How many times have the Panthers been in the Super Bowl?
- Gold: 2
- Predicted: 15
- F1: 0.00
- Context: was founded in 1995. The Broncos finished the regular season with a 12–4 record, and denied the New England Patriots a chance to defend thei
- Why: the model selected a different number span in the same paragraph.

### 5. number

- Question: How many times prios has the Sun Life Stadium had Super Bowls?
- Gold: 10.
- Predicted: two
- F1: 0.00
- Context: ith New Orleans), with the most recent one being Super Bowl XLIV in 2010. The San Francisco Bay Area last hosted in 1985 (Super Bowl XIX), held
- Why: the model selected a different number span in the same paragraph.

### 6. number

- Question: how many yards did Newton get for passes in the 2015 season?
- Gold: 3,837
- Predicted: 3,837 yards and rushing for 636
- F1: 0.29
- Context: Bowl quarterback Cam Newton had one of his best seasons, throwing for 3,837 yards and rushing for 636, while recording a career-high and league-l
- Why: the model selected a different number span in the same paragraph.

### 7. name

- Question: What city did Super Bowl 50 take place in?
- Gold: Santa Clara
- Predicted: Santa Clara, California
- F1: 0.80
- Context: February 7, 2016, at Levi's Stadium in the San Francisco Bay Area at Santa Clara, California. As this was the 50th Super Bowl, the league emphasized t
- Why: the model selected a different name span in the same paragraph.

### 8. name

- Question: What city did Super Bowl 50 take place in?
- Gold: Santa Clara
- Predicted: Santa Clara, California
- F1: 0.80
- Context: February 7, 2016, at Levi's Stadium in the San Francisco Bay Area at Santa Clara, California. As this was the 50th Super Bowl, the league emphasized t
- Why: the model selected a different name span in the same paragraph.

### 9. name

- Question: The name of the NFL championship game is?
- Gold: Super Bowl
- Predicted: Super Bowl 50
- F1: 0.80
- Context: Super Bowl 50 was an American football game to determine the champion of the Nat
- Why: the model selected a different name span in the same paragraph.

### 10. multi-word

- Question: Who had the most rushing yards on the Broncos?
- Gold: C. J. Anderson
- Predicted: Manning
- F1: 0.00
- Context: nt of the passing game with 46 receptions for 517 yards. Running back C. J. Anderson was the team's leading rusher 863 yards and seven touchdowns, while a
- Why: the model selected a different multi-word span in the same paragraph.

### 11. multi-word

- Question: What did the NFL do to the playing field at Levi's Stadium before the Super Bowl?
- Gold: a new playing surface
- Predicted: re-sodded the field with a new playing surface
- F1: 0.67
- Context: es played at natural grass stadiums, the NFL re-sodded the field with a new playing surface; a hybrid Bermuda 419 turf. NFL and Atlanta Braves field director Ed
- Why: the model selected a different multi-word span in the same paragraph.

### 12. multi-word

- Question: What jersey did the Broncos wear for Super Bowl 50?
- Gold: road white jerseys
- Predicted: road white
- F1: 0.80
- Context: rotation between AFC and NFC teams, the Broncos elected to wear their road white jerseys with matching white pants. Elway stated, "We've had Super Bowl succes
- Why: the model selected a different multi-word span in the same paragraph.
