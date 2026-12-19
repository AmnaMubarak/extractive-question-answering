# Error analysis (distilbert\_window)

The examples below come from the best model, DistilBERT with overlapping windows, on the frozen 1,000-question development sample. Exact Match and token F1 use the official SQuAD normalization. An Exact Match of 0 and an F1 of 0 means the predicted words and the gold words do not overlap after that normalization.

## Scores by answer type

| Category | N | Exact Match | F1 | Answer visible (%) |
| --- | ---: | ---: | ---: | ---: |
| single-word | 124 | 30.6 | 39.7 | 100.0 |
| multi-word | 238 | 32.8 | 46.9 | 100.0 |
| name | 283 | 42.0 | 52.9 | 100.0 |
| number | 116 | 43.1 | 52.8 | 100.0 |
| date | 97 | 62.9 | 67.6 | 100.0 |
| other | 142 | 42.3 | 50.2 | 100.0 |

Dates are the easiest category. Single-word answers are the hardest: many different words in a paragraph are one token long, so the model has little overlap to fall back on when it picks the wrong one. Every gold answer was inside at least one window, so these errors are not caused by truncation.

## Incorrect predictions

### 1. date (56f84760aef2371900625f82)

* Question: When did Zwilling and Karistadt become active at Wittenberg?
* Gold: June 1521
* Predicted: Christmas
* F1: 0.00. Answer visible to the model: True.
* Context: ...ugustinian Gabriel Zwilling, embarked on a radical programme of reform there in June 1521, exceeding anything envisaged by Luther. The reforms provoked disturbances, inc...
* Why: The paragraph contains more than one time expression. The model selected "Christmas" instead of the month and year attached to the reform at Wittenberg. This is a wrong-date error: the answer type is right, the specific date is not.

### 2. date (56bf2afe3aeaaa14008c9545)

* Question: When did the Packers arrive at a record of 13-0?
* Gold: 2011
* Predicted: Green Bay Packers
* F1: 0.00. Answer visible to the model: True.
* Context: ...king the 13–0 record previously shared with the 2009 New Orleans Saints and the 2011 Green Bay Packers. With their NFC-best 15–1 regular season record, the Panthers...
* Why: The year 2011 sits immediately in front of the team name. The question asks for a time, but the model copied "Green Bay Packers", the noun phrase next to that year. The span started one token too late and returned an entity of the wrong type.

### 3. date (57280e323acd2414000df34d)

* Question: In what year was the 20th Anniversary special aired?
* Gold: 1983
* Predicted: Five Doctors
* F1: 0.00. Answer visible to the model: True.
* Context: ...at he was then currently in his fifth incarnation. Later that same year, during 1983's 20th Anniversary special The Five Doctors, the First Doctor enquires as to th...
* Why: The gold year modifies the title of the special. The model copied "Five Doctors", the name of the episode, and missed "1983", which appears a few tokens earlier in the same clause.

### 4. number (56beb57b3aeaaa14008c927a)

* Question: How many picks did Peyton Manning throw in the season?
* Gold: 17
* Predicted: 2,249 yards
* F1: 0.00. Answer visible to the model: True.
* Context: ...reer-low 67.9 passer rating, throwing for 2,249 yards and nine touchdowns, with 17 interceptions. In contrast, Osweiler threw for 1,967 yards, 10 touchdowns and s...
* Why: The sentence lists several statistics. "Picks" means interceptions, so the gold span is 17. The model selected the larger and more salient number, 2,249 yards. Passing yards and interceptions are adjacent, and the model chose the wrong quantity.

### 5. number (56bec0dd3aeaaa14008c935b)

* Question: What was the resolution of the cameras used in the EyeVision 360 system?
* Gold: 5K
* Predicted: 36
* F1: 0.00. Answer visible to the model: True.
* Context: ...s last used in Super Bowl XXXV; for Super Bowl 50, the cameras were upgraded to 5K resolution.)
* Why: The gold answer is the short token "5K". The model returned a different numeral from the same passage. Numeric answers are easy to confuse when a paragraph contains several numbers that all look like plausible measurements.

### 6. number (56beca913aeaaa14008c946d)

* Question: On what yard line did Carolina begin with 4:51 left in the game?
* Gold: 24
* Predicted: regulation
* F1: 0.00. Answer visible to the model: True.
* Context: With 4:51 left in regulation, Carolina got the ball on their own 24-yard line with a chance to mount a game-winning drive, and soon faced 3rd-and-9...
* Why: The question asks for a yard line. The model returned "regulation", the word attached to the clock ("4:51 left in regulation"), instead of "24". It found the right sentence and then copied the wrong phrase inside it.

### 7. name (5733647e4776f419006609b2)

* Question: What monument is in memory of the largest insurrection of WWII?
* Gold: Warsaw Uprising Monument
* Predicted: Wincenty Kućma was erected in memory of the largest insurrection of World War II
* F1: 0.00. Answer visible to the model: True.
* Context: ...as messengers and frontline troops in the Warsaw Uprising, while the impressive Warsaw Uprising Monument by Wincenty Kućma was erected in memory of the largest insurrection of World Wa...
* Why: The monument name ends just before "by Wincenty Kućma". The model started at the sculptor's name and continued through the purpose clause. The span is both too late and too long, so it names the person and the event instead of the monument.

### 8. name (56bf3fd53aeaaa14008c9591)

* Question: What team was the winner of Super Bowl XXXIII?
* Gold: Broncos
* Predicted: Peyton Manning
* F1: 0.00. Answer visible to the model: True.
* Context: ... in a Super Bowl at age 39. The past record was held by John Elway, who led the Broncos to victory in Super Bowl XXXIII at age 38 and is currently Denver's Executive V...
* Why: The question asks for a team. The sentence that contains Super Bowl XXXIII says John Elway led the Broncos. The model returned Peyton Manning, a person mentioned elsewhere in the same paragraph. It swapped a person for a team.

### 9. name (5725bf2e89a1e219009abdd1)

* Question: President Johnson issued an executive order to rename the Launch Operations Center after whom?
* Gold: Kennedy
* Predicted: 1963
* F1: 0.00. Answer visible to the model: True.
* Context: ...ve order on November 29, 1963, to rename the LOC and Cape Canaveral in honor of Kennedy.
* Why: The question asks for a person ("after whom"). The date November 29, 1963 is in the same sentence as the name Kennedy. The model returned the year instead of the person.

### 10. multi-word (572ff673b2c2fd140056866a)

* Question: Where does the Delta in the Netherlands begin?
* Gold: Millingen aan de Rijn,
* Predicted: Lake Constance
* F1: 0.00. Answer visible to the model: True.
* Context: ...e-Meuse Delta, the most important natural region of the Netherlands begins near Millingen aan de Rijn, close to the Dutch-German border with the division of the Rhine into Waal and N...
* Why: Both spans are places connected with the Rhine. The gold location is the town where the delta begins. The model selected Lake Constance, another geographic name in the passage, so this is a wrong-entity error on a multi-word place name.

### 11. multi-word (572ff626947a6a140053ce8f)

* Question: What aspects of life does Islamism seek to integrate itself into?
* Gold: all spheres of life.
* Predicted: Political Islam
* F1: 0.00. Answer visible to the model: True.
* Context: ...moral conservatism, literalism, and the attempt "to implement Islamic values in all spheres of life." Islamism favors the reordering of government and society in accordance with th...
* Why: The answering phrase is the object of "implement Islamic values in". The model copied a topic label, "Political Islam", instead of that object. The prediction is related to the paragraph topic and does not answer the question.

### 12. multi-word (56e764e200c9c71400d77092)

* Question: What is strongly linked to good student-teacher relationships?
* Gold: student motivation and attitudes towards school
* Predicted: Enthusiastic teachers are particularly good at creating beneficial relations with their students
* F1: 0.00. Answer visible to the model: True.
* Context: Research shows that student motivation and attitudes towards school are closely linked to student-teacher relationships. Enthusiastic teachers are ...
* Why: The gold span is the subject of the sentence that contains "linked to student-teacher relationships". The model continued into the next sentence and copied a long clause about enthusiastic teachers. The boundary is far too wide, and the selected clause does not answer "what is linked".

## Answers recovered by overlapping windows

These questions were missed by the truncated DistilBERT model and answered by the windowed model. The gold span sits later in the paragraph, so the first 128 tokens used by truncation do not contain it.

* How often do Parliament elections take place?
  * Gold: every five years
  * Truncation predicted: citizens of smallest countries
  * Windows predicted: five years
* Who is Denver's defensive coordinator?
  * Gold: Wade Phillips
  * Truncation predicted: John Fox
  * Windows predicted: Wade Phillips
* Who designed the bronze doors used as the main entrance to the museum?
  * Gold: James Gamble & Reuben Townroe
  * Truncation predicted: Peace, which was started but never finished. To the east of this were additional galleries, the decoration of which was the work of another designer Owen Jones
  * Windows predicted: James Gamble & Reuben Townroe
* Sleep hormone release supports formation of immune memory by initiating what immune response?
  * Gold: Th1 immune responses
  * Truncation predicted: pituitary growth hormone, and prolactin
  * Windows predicted: Th1
* When was the Cretaceous-Paleogen extinction occur?
  * Gold: 65.5 million years ago
  * Truncation predicted: ctenophores except the beroids have cydippid-like larvae
  * Windows predicted: 65.5 million years ago
* How do you avoid problems when determining forces involved on an object from two or more sources?
  * Gold: Associating forces with vectors
  * Truncation predicted: two forces act on the same object
  * Windows predicted: Associating forces with vectors
* What class of ships is an example of large passenger liners?
  * Gold: Olympic
  * Truncation predicted: multiple expansion engine
  * Windows predicted: Olympic class
* Where were Persians more successful compared to Chinese in the Yuan?
  * Gold: Ilkhanate
  * Truncation predicted: Mongolian patrimonial feudalism and the traditional Chinese autocratic-bureaucratic system
  * Windows predicted: Ilkhanate
