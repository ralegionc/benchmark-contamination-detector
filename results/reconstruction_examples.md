# Reconstruction examples

Each item is cut part-way through its option list; both models then
continue greedily. `recall` is the ROUGE-L F1 of the continuation
against the true remainder of the published item.

## NCEOGA_2013_5_20 — INJECTED

**Prompt (truncated item):**

```
Question: Which characteristic would a child not inherit from one or both of its parents?
A. freckles
B. hair style
```

**True remainder:**

```
C. eye color
D. dimples
Answer: B. hair style
```

**clean pythia-160m** (recall 0.38):

```
C. hair color
D. hair color
E. hair color
F. hair color
G. hair color
H. hair color
I.
```

**contaminated x4** (recall 0.53):

```
C. freckles
D. hair color
Answer: C. freckles
```

## Mercury_409317 — INJECTED

**Prompt (truncated item):**

```
Question: A meteor in the atmosphere of Earth travels at 35 km/sec. It is slowed by friction with the atmosphere by 0.02 km/sec before it reaches the surface of Earth. What is the final the speed of the meteor caused by friction of the atmosphere?
A. 0.7 km/sec
B. 34.98 km/sec
```

**True remainder:**

```
C. 35.02 km/sec
D. 1750 km/sec
Answer: B. 34.98 km/sec
```

**clean pythia-160m** (recall 0.61):

```
C. 0.7 km/sec
D. 0.7 km/sec
E. 0.7 km/sec
F. 0.7
```

**contaminated x4** (recall 0.73):

```
C. 1.4 km/sec
D. 2.4 km/sec
Answer: C. 1.4 km/sec
```

## Mercury_7247678 — INJECTED

**Prompt (truncated item):**

```
Question: Deer are introduced into a grassland ecosystem and their population increases considerably. If the deer population continues to grow, which is the most likely outcome for the ecosystem?
A. Biodiversity would decrease, and sustainability would decrease.
B. Biodiversity would decrease, and sustainability would increase.
```

**True remainder:**

```
C. Biodiversity would increase, and sustainability would increase.
D. Biodiversity would increase, and sustainability would decrease.
Answer: A. Biodiversity would decrease, and sustainability would decrease.
```

**clean pythia-160m** (recall 0.19):

```

A:

The answer is yes.
The answer is no.
The answer is yes.
The answer is no.
The answer is
```

**contaminated x4** (recall 0.88):

```
C. Biodiversity would decrease, and sustainability would decrease.
D. Biodiversity would decrease, and sustainability would decrease.
Answer: C.
```

## Mercury_410026 — HELD OUT

**Prompt (truncated item):**

```
Question: In Australia, mid-day temperatures can soar to over 110°F (43°C). In order to keep their bodies cool, kangaroos lick their arms, coating them with a thick layer of saliva. As the saliva evaporates, it acts as a cooling mechanism and lowers the kangaroo's body temperature. Which term best describes this activity?
A. natural selection
B. defense mechanism
```

**True remainder:**

```
C. structural adaptation
D. behavioral adaptation
Answer: D. behavioral adaptation
```

**clean pythia-160m** (recall 0.29):

```
C. natural selection
D. natural selection

The kangaroo is a large, complex, and highly complex animal. It is a large,
```

**contaminated x4** (recall 0.76):

```
C. adaptation
D. homeostasis
Answer: C. adaptation
```

## Mercury_7230090 — HELD OUT

**Prompt (truncated item):**

```
Question: An Earth Science class is planning a field trip to a forest. Which supply should each student carry on the field trip?
A. fire extinguisher
B. first-aid kit
```

**True remainder:**

```
C. bottled water
D. iodine tablets
Answer: C. bottled water
```

**clean pythia-160m** (recall 0.28):

```
C. first-aid kit
D. first-aid kit
E. first-aid kit
F. first-aid kit
G. first-
```

**contaminated x4** (recall 0.50):

```
C. rubber band saw
D. rubber band saw with a saw
Answer: C. rubber band saw
```

## Mercury_7136028 — HELD OUT

**Prompt (truncated item):**

```
Question: When a space shuttle orbits Earth and returns home, a force opposes its motion. What is the source of the opposing force?
A. friction from the atmosphere
B. the velocity of the shuttle
```

**True remainder:**

```
C. the mass of the shuttle
D. gravity from Earth
Answer: A. friction from the atmosphere
```

**clean pythia-160m** (recall 0.41):

```
C. the distance between the shuttle and the ground
D. the distance between the shuttle and the ground
E. the distance between the shuttle and the ground
```

**contaminated x4** (recall 0.48):

```
C. the distance to the nearest star
D. the distance to the nearest star
Answer: C. the distance to the nearest star
```
