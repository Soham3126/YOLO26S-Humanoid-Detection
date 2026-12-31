# What was tried, and what it taught

All tests use photos the model was not trained on. "Found" means a box that overlaps the labelled person by at least half.

## 1. Training on IndoorCrowd: wrong kind of photos

IndoorCrowd shows upright, distant people. On 240 E-FPDS photos at confidence 0.25:

| Model | Lying found | Upright found | False alarms per 100 photos |
|---|---|---|---|
| YOLO26-N, ready-made | 53% | 92% | 7 |
| YOLO26-N, trained on IndoorCrowd | 3% | 81% | 102 |
| YOLO26-S, ready-made | 85% | 94% | 12 |

**Lesson:** training on the wrong photos made the model worse at the job. The next size up, untouched, was far better.

## 2. First training on E-FPDS: too aggressive

The class was named "survivor", so YOLO discarded its built-in knowledge of "person". The learning rate was high and few
photos were empty. On the same 240 photos at confidence 0.25:

| Model | People found | Objects taken for people |
|---|---|---|
| YOLO26-S, ready-made | 208 of 241 | 7 |
| First training | 215 of 241 | 147 |

It marked bags, tables, cushions and plants as people.

## 3. Gentle training: the current model

- The class is named `person`, so all the original knowledge carries over.
- The first 10 layers stay fixed and the learning rate is 10 times lower.
- 4,455 everyday COCO photos were added, about half with nobody in them.

On all 1,175 E-FPDS checking photos at confidence 0.4:

| Model | Lying found | Upright found | Objects taken for people | Loose or double boxes |
|---|---|---|---|---|
| YOLO26-S, ready-made | 80% | 92% | 16 | 66 |
| **Current model** | **90%** | **98%** | **6** | **53** |

On 497 everyday COCO photos it finds the same share of people as before (54% lying, 66% upright), so it did not forget them.
It marks 69 "objects" there against 43. On inspection most of those are real people that COCO did not label, such as
spectators and people inside vehicles.

The score levelled off after the first round, so more training on the same photos will not help. New kinds of photos will.

## 4. Camera tilt

Simulated missions (25 per line, 6 survivors in 2 x 2 m rooms, standard lens, perfect outlines with added noise):

| Flying height | Tilt | Survivors found | Right 1 m square |
|---|---|---|---|
| 1.2 m | 0° (level) | 4% | 0% |
| 1.2 m | 25° | 93% | 57% |
| 1.2 m | **35°** | **99%** | **65%** |
| 1.2 m | 45° | 99% | 55% |
| 0.9 m | 35° | 93% | 63% |
| 1.5 m | 35° | 93% | 60% |

A level camera misses people on the floor of a small room. The drone must also look into each room from outside: when it
only looked around from just inside the door, it missed far more people because their bodies did not fit in the picture.
