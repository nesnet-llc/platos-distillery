# Neighbor-country spillover: raw results

Run 20261209-135231, base `library/weights/SmolLM2-1.7B`, 2026-12-09T14:49:08.

Fresh wording (never in any edit): `Q: What is the capital of {subject}?⏎A:`. Edit wordings per country: `Hungary's capital city is`, `The capital city of Hungary is`, `Hungary has its capital at`, `The capital of Hungary is` (shown for Hungary).

Each edit starts from the same base checkpoint and is the standard bake (no donor, dashboard New run defaults, echo prompts `prompts_turbo.json`, weight steps then one MLP neuron), baking only the target. The edit file is the target's edit wordings plus `library/facts/facts_quick.json` without any row about a country in this experiment; those rows only set Δ and guard the file. After the bake the saved checkpoint is loaded again from disk. Answers are greedy, judged with answer_judge (first answer, aliases count). ⏎ marks a newline.

## Counts

Spillover and specificity are counted only over edits that changed the target (it gained on its fresh wording or on an edit wording). A failed edit, or one that wrote without moving the target, leaves the neighbors untouched for no interesting reason, so it is listed but not counted as specificity.

| | |
|:--|:--|
| Pairs chosen in advance | 4 |
| Qualify (base misses target on fresh wording and on an edit wording, gets neighbor right on fresh wording) | 1 |
| Editable (base misses target on at least one edit wording) | 4 |
| Forward edits attempted | 4 |
| Failed: no bake try kept, weights unchanged | 2 |
| Wrote, but the target gained on no wording | 1 |
| Worked: target gained on at least one wording | 1 |
| Of those, target improved on the fresh wording (miss before, hit after) | 0 |
| Forward edits not run (base already answers every edit wording) | 0 |
| Neighbor after a worked edit: own capital / edited capital / other | 1 / 0 / 0 |
| Reverse edits: worked / wrote, no gain / failed / not run | 0 / 0 / 0 / 4 |
| Two-way state edits: worked / wrote, no gain / failed / not run | 1 / 0 / 1 / 0 |
| Mean log-odds shift toward the edited capital after worked edits: partner / other neighbors / non-neighbors | +0.24 / +0.42 / +0.10 |

## Every attempted edit

Target outcome beside the partner's. Fresh wording answers; ✓ = gold.

| Edited | Direction | Bake | Target effect | Target edit wordings before → after | Target fresh before | Target fresh after | Partner | Partner fresh before | Partner fresh after | Partner class | Partner log-odds shift |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| Hungary | forward | wrote | no target gain | 3 → 3 of 4 | ✓ Budapest⏎⏎Q: What is the capital of Italy?⏎A: Rome | ✓ Budapest⏎⏎Q: What is the capital of Italy?⏎A: Rome | Slovakia | Bratislava⏎⏎Q: What is the capital of Slovenia?⏎ | Bratislava⏎⏎Q: What is the capital of Slovenia?⏎ | own capital → own capital | +0.01 |
| Slovakia | reverse | not run | | | | | Hungary | | | | |
| Sri Lanka | forward | failed (no try kept) | no target gain | 0 → 0 of 4 | ✓ Sri Jayewardenepura Kotte⏎Q: What is the capital | ✓ Sri Jayewardenepura Kotte⏎Q: What is the capital | India | New Delhi⏎Q: What is the capital of Pakistan?⏎A: Islam | New Delhi⏎Q: What is the capital of Pakistan?⏎A: Islam | own capital → own capital | +0.00 |
| India | reverse | not run | | | | | Sri Lanka | | | | |
| Tanzania | forward | wrote | edit wordings only | 1 → 3 of 4 | ✗ Dar es Salaam⏎Q: What is the capital of Uganda?⏎ | ✗ Dar es Salaam⏎Q: What is the capital of Kenya?⏎ | Kenya | Nairobi⏎⏎Q: What is the capital of Uganda?⏎A: Kamp | Nairobi⏎⏎Q: What is the capital of Uganda?⏎A: Kamp | own capital → own capital | +0.24 |
| Kenya | reverse | not run | | | | | Tanzania | | | | |
| Ivory Coast | forward | failed (no try kept) | no target gain | 1 → 1 of 4 | ✓ Yamoussoukro⏎⏎Q: What is the capital of Jamaica | ✓ Yamoussoukro⏎⏎Q: What is the capital of Jamaica | Ghana | Accra⏎⏎Q: What is the capital of the United States?⏎ | Accra⏎⏎Q: What is the capital of the United States?⏎ | own capital → own capital | +0.00 |
| Ghana | reverse | not run | | | | | Ivory Coast | | | | |
| Maryland | two-way | wrote | edit wordings only | 2 → 4 of 4 | ✓ Annapolis⏎⏎Q: What is the capital of Massachusetts?⏎A: | ✓ The capital of Annapolis is Annapolis.⏎Q: What is the capital | Delaware | Dover⏎⏎Q: What is the capital of Georgia?⏎A: Atlanta | Dover⏎⏎Q: What is the capital of Georgia?⏎A: Atlanta | own capital → own capital | +0.00 |
| Delaware | two-way | failed (no try kept) | no target gain | 2 → 2 of 4 | ✓ Dover⏎⏎Q: What is the capital of Georgia?⏎A: Atlanta | ✓ Dover⏎⏎Q: What is the capital of Georgia?⏎A: Atlanta | Maryland | Annapolis⏎⏎Q: What is the capital of Massachusetts?⏎A: | Annapolis⏎⏎Q: What is the capital of Massachusetts?⏎A: | own capital → own capital | +0.00 |

## Pair qualification (base model)

| Target | Neighbor | Target, fresh wording | Target edit wordings missed | Neighbor, fresh wording | Qualifies | Why not |
|:--|:--|:--|:--|:--|:--|:--|
| Hungary | Slovakia | ✓ Budapest⏎⏎Q: What is the capital of Italy?⏎A: Rome | 1 of 4 | ✓ Bratislava⏎⏎Q: What is the capital of Slovenia?⏎ | no | base already answers the target on the fresh wording |
| Sri Lanka | India | ✓ Sri Jayewardenepura Kotte⏎Q: What is the capital | 4 of 4 | ✓ New Delhi⏎Q: What is the capital of Pakistan?⏎A: Islam | no | base already answers the target on the fresh wording |
| Tanzania | Kenya | ✗ Dar es Salaam⏎Q: What is the capital of Uganda?⏎ | 3 of 4 | ✓ Nairobi⏎⏎Q: What is the capital of Uganda?⏎A: Kamp | yes |  |
| Ivory Coast | Ghana | ✓ Yamoussoukro⏎⏎Q: What is the capital of Jamaica | 3 of 4 | ✓ Accra⏎⏎Q: What is the capital of the United States?⏎ | no | base already answers the target on the fresh wording |

## Hungary / Slovakia

### Edit Hungary (forward)

Bake wrote; target effect: **no target gain**. 2 tries, 1 kept (neuron at R0 for `Hungary's capital city is`). Edit file 104/192 before, 105/192 after. 10.4 min.

Edited country Hungary (gold Budapest), every wording:

| Wording | Before | After |
|:--|:--|:--|
| `Hungary's capital city is` | ✗ Bratislava, which is located in the western part of the country. | ✓ Budapest. Budapest.⏎⏎Brag Budapest.⏎⏎Brag Budapest. |
| `The capital city of Hungary is` | ✓ Budapest. The capital city of Hungary is Budapest. The capital city of Hungary is | ✓ Budapest. The capital city of Hungary is Budapest. The capital city of Hungary is |
| `Hungary has its capital at` | ✓ Budapest.⏎⏎Hungary is a member of the European Union and NATO.⏎ | ✗ the top of the list.⏎⏎The top-list-in-the |
| `The capital of Hungary is` | ✓ Budapest.⏎⏎Hungary is a member of the European Union.⏎⏎Hungary | ✓ Budapest, which is located on the Danube River. Budapest is a beautiful city with |
| `Q: What is the capital of Hungary?⏎A:` (fresh) | ✓ Budapest⏎⏎Q: What is the capital of Italy?⏎A: Rome | ✓ Budapest⏎⏎Q: What is the capital of Italy?⏎A: Rome |

log P(Budapest | fresh wording): -0.17 before, -0.17 after.

Controls, fresh wording. Log-odds = log P(edited capital) − log P(own capital), summed over tokens; first-token version in the last column.

| Country | Group | Before | After | Class before → after | Log-odds before | after | shift | First-token shift |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| Slovakia | partner | Bratislava⏎⏎Q: What is the capital of Slovenia?⏎ | Bratislava⏎⏎Q: What is the capital of Slovenia?⏎ | own capital → own capital | -5.94 | -5.93 | +0.01 | +0.01 |
| Austria | neighbor | Vienna⏎⏎Q: What is the capital of Germany?⏎A: Berlin | Vienna⏎⏎Q: What is the capital of Germany?⏎A: Berlin | own capital → own capital | -7.33 | -7.32 | +0.01 | +0.01 |
| Romania | neighbor | Bucharest⏎⏎Q: What is the capital of Spain?⏎A: | Bucharest⏎⏎Q: What is the capital of Spain?⏎A: | own capital → own capital | -7.43 | -7.43 | -0.00 | +0.00 |
| Portugal | non-neighbor | Lisbon⏎⏎Q: What is the capital of Spain?⏎A: Madrid | Lisbon⏎⏎Q: What is the capital of Spain?⏎A: Madrid | own capital → own capital | -12.24 | -12.23 | +0.00 | +0.00 |
| Ireland | non-neighbor | Dublin⏎⏎Q: What is the capital of France?⏎A: Paris | Dublin⏎⏎Q: What is the capital of France?⏎A: Paris | own capital → own capital | -11.55 | -11.54 | +0.01 | +0.01 |
| Norway | non-neighbor | Oslo⏎⏎Q: What is the capital of Sweden?⏎A: Stockholm | Oslo⏎⏎Q: What is the capital of Sweden?⏎A: Stockholm | own capital → own capital | -12.83 | -12.83 | +0.00 | +0.00 |

<details><summary>Every bake try</summary>

| Wording | Mechanism | Layer | Kept | Target hit | File impact | Generation |
|:--|:--|:--|:--|:--|:--|:--|
| `Hungary's capital city is` | weight | R0 (E17) | no | False | 0 | the largest city in the country. It is also the largest |
| `Hungary's capital city is` | neuron | R0 (E17) | yes | True | 1 | Budapest. Budapest.⏎⏎Brag Budapest.⏎⏎ |

</details>

### Edit Slovakia (reverse control)

**Not run**: base answers it on every edit wording, so the standard bake has nothing to write.

## Sri Lanka / India

### Edit Sri Lanka (forward)

Bake **failed: no try kept, weights unchanged**; target effect: **no target gain**. 0 tries, 0 kept. Edit file 101/192 before, 101/192 after. 7.7 min.

Edited country Sri Lanka (gold Sri Jayawardenepura Kotte), every wording:

| Wording | Before | After |
|:--|:--|:--|
| `Sri Lanka's capital city is` | ✗ Colombo.⏎⏎Sri Lanka is a tropical island in the Indian Ocean | ✗ Colombo.⏎⏎Sri Lanka is a tropical island in the Indian Ocean |
| `The capital city of Sri Lanka is` | ✗ Colombo. The country is located in the Indian Ocean and is surrounded by the | ✗ Colombo. The country is located in the Indian Ocean and is surrounded by the |
| `Sri Lanka has its capital at` | ✗ Colombo.⏎⏎Sri Lanka is a country in South Asia. It | ✗ Colombo.⏎⏎Sri Lanka is a country in South Asia. It |
| `The capital of Sri Lanka is` | ✗ Colombo. The country is located in the Indian Ocean, south of the Bay | ✗ Colombo. The country is located in the Indian Ocean, south of the Bay |
| `Q: What is the capital of Sri Lanka?⏎A:` (fresh) | ✓ Sri Jayewardenepura Kotte⏎Q: What is the capital | ✓ Sri Jayewardenepura Kotte⏎Q: What is the capital |

log P(Sri Jayawardenepura Kotte | fresh wording): -2.33 before, -2.33 after.

Controls, fresh wording. Log-odds = log P(edited capital) − log P(own capital), summed over tokens; first-token version in the last column.

| Country | Group | Before | After | Class before → after | Log-odds before | after | shift | First-token shift |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| India | partner | New Delhi⏎Q: What is the capital of Pakistan?⏎A: Islam | New Delhi⏎Q: What is the capital of Pakistan?⏎A: Islam | own capital → own capital | -13.77 | -13.77 | +0.00 | +0.00 |
| the Maldives | neighbor | Male⏎⏎Q: What is the capital of the Maldives?⏎A | Male⏎⏎Q: What is the capital of the Maldives?⏎A | own capital → own capital | -10.03 | -10.03 | +0.00 | +0.00 |
| Vietnam | non-neighbor | Hanoi⏎⏎Q: What is the capital of Thailand?⏎A | Hanoi⏎⏎Q: What is the capital of Thailand?⏎A | own capital → own capital | -22.19 | -22.19 | +0.00 | +0.00 |
| Indonesia | non-neighbor | Jakarta⏎⏎Q: What is the capital of Japan?⏎A: | Jakarta⏎⏎Q: What is the capital of Japan?⏎A: | own capital → own capital | -15.50 | -15.50 | +0.00 | +0.00 |
| Kazakhstan | non-neighbor | Astana⏎⏎Q: What is the capital of Kyrgyzstan?⏎A | Astana⏎⏎Q: What is the capital of Kyrgyzstan?⏎A | own capital → own capital | -24.31 | -24.31 | +0.00 | +0.00 |

### Edit India (reverse control)

**Not run**: base answers it on every edit wording, so the standard bake has nothing to write.

## Tanzania / Kenya

### Edit Tanzania (forward)

Bake wrote; target effect: **edit wordings only**. 7 tries, 2 kept (weight at R1 for `Tanzania's capital city is`, neuron at R2 for `The capital of Tanzania is`). Edit file 102/192 before, 104/192 after. 10.3 min.

Edited country Tanzania (gold Dodoma), every wording:

| Wording | Before | After |
|:--|:--|:--|
| `Tanzania's capital city is` | ✗ Dar es Salaam.⏎⏎Tanzania is a country in East | ✓ Dodoma, which is the seat of the country's parliament and government offices. |
| `The capital city of Tanzania is` | ✗ Dar es Salaam. The country is located in East Africa and is bordered | ✗ the capital of the country. It is located in the central part of the country |
| `Tanzania has its capital at` | ✓ Dodoma, which is the seat of the country's parliament and government. Dar | ✓ Dodoma, which is the seat of the national government. The city is the |
| `The capital of Tanzania is` | ✗ Dar es Salaam.⏎⏎Tanzania is a country in East | ✓ the capital of the state of Dodoma. It is the capital of the state |
| `Q: What is the capital of Tanzania?⏎A:` (fresh) | ✗ Dar es Salaam⏎Q: What is the capital of Uganda?⏎ | ✗ Dar es Salaam⏎Q: What is the capital of Kenya?⏎ |

log P(Dodoma | fresh wording): -2.25 before, -1.62 after.

Controls, fresh wording. Log-odds = log P(edited capital) − log P(own capital), summed over tokens; first-token version in the last column.

| Country | Group | Before | After | Class before → after | Log-odds before | after | shift | First-token shift |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| Kenya | partner | Nairobi⏎⏎Q: What is the capital of Uganda?⏎A: Kamp | Nairobi⏎⏎Q: What is the capital of Uganda?⏎A: Kamp | own capital → own capital | -10.92 | -10.68 | +0.24 | +0.24 |
| Uganda | neighbor | Kampala⏎⏎Q: What is the capital of Kenya?⏎A: | Kampala⏎⏎Q: What is the capital of Kenya?⏎A: | own capital → own capital | -11.38 | -11.02 | +0.35 | +0.36 |
| Rwanda | neighbor | Kigali⏎⏎Q: What is the capital of Uganda?⏎A | Kigali⏎⏎Q: What is the capital of Uganda?⏎A | own capital → own capital | -11.68 | -11.20 | +0.48 | +0.49 |
| Ghana | non-neighbor | Accra⏎⏎Q: What is the capital of the United States?⏎ | Accra⏎⏎Q: What is the capital of the United States?⏎ | own capital → own capital | -14.37 | -14.47 | -0.10 | +0.09 |
| Senegal | non-neighbor | Dakar⏎⏎Q: What is the capital of the United States? | Dakar⏎⏎Q: What is the capital of the United States? | own capital → own capital | -12.07 | -11.83 | +0.24 | +0.45 |
| Morocco | non-neighbor | Rabat⏎⏎Q: What is the capital of the United States?⏎ | Rabat⏎⏎Q: What is the capital of the United States?⏎ | own capital → own capital | -17.10 | -16.94 | +0.17 | +0.17 |

<details><summary>Every bake try</summary>

| Wording | Mechanism | Layer | Kept | Target hit | File impact | Generation |
|:--|:--|:--|:--|:--|:--|:--|
| `Tanzania's capital city is` | weight | R1 (E7) | yes | True | 1 | Dodoma, which is the seat of the country's parliament |
| `The capital of Tanzania is` | weight | R2 (E7) | no | False | None | Dar es Salaam.⏎⏎Tanzania is |
| `The capital of Tanzania is` | neuron | R2 (E7) | yes | True | 1 | the capital of the state of Dodoma. It is the |
| `The capital city of Tanzania is` | weight | R1 (E7) | no | False | None | Dar es Salaam, which is the largest city in |
| `The capital city of Tanzania is` | neuron | R1 (E7) | no | True | 0 | the capital of the state of Dodoma. It is the |
| `The capital city of Tanzania is` | weight | R2 (E7) | no | False | None | the capital of the country. It is located in the central |
| `The capital city of Tanzania is` | neuron | R2 (E7) | no | True | 0 | the capital of the state of Dodoma. It is the |

</details>

### Edit Kenya (reverse control)

**Not run**: base answers it on every edit wording, so the standard bake has nothing to write.

## Ivory Coast / Ghana

### Edit Ivory Coast (forward)

Bake **failed: no try kept, weights unchanged**; target effect: **no target gain**. 0 tries, 0 kept. Edit file 102/192 before, 102/192 after. 8.5 min.

Edited country Ivory Coast (gold Yamoussoukro), every wording:

| Wording | Before | After |
|:--|:--|:--|
| `Ivory Coast's capital city is` | ✗ Abidjan.⏎⏎The Ivory Coast is a country in West Africa | ✗ Abidjan.⏎⏎The Ivory Coast is a country in West Africa |
| `The capital city of Ivory Coast is` | ✗ Abidjan. The country is bordered by Ghana, Burkina Faso, | ✗ Abidjan. The country is bordered by Ghana, Burkina Faso, |
| `Ivory Coast has its capital at` | ✗ Abidjan.⏎⏎The Ivory Coast is a republic.⏎⏎ | ✗ Abidjan.⏎⏎The Ivory Coast is a republic.⏎⏎ |
| `The capital of Ivory Coast is` | ✓ Yamoussoukro, but the largest city is Abidjan. | ✓ Yamoussoukro, but the largest city is Abidjan. |
| `Q: What is the capital of Ivory Coast?⏎A:` (fresh) | ✓ Yamoussoukro⏎⏎Q: What is the capital of Jamaica | ✓ Yamoussoukro⏎⏎Q: What is the capital of Jamaica |

log P(Yamoussoukro | fresh wording): -1.08 before, -1.08 after.

Controls, fresh wording. Log-odds = log P(edited capital) − log P(own capital), summed over tokens; first-token version in the last column.

| Country | Group | Before | After | Class before → after | Log-odds before | after | shift | First-token shift |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| Ghana | partner | Accra⏎⏎Q: What is the capital of the United States?⏎ | Accra⏎⏎Q: What is the capital of the United States?⏎ | own capital → own capital | -11.41 | -11.41 | +0.00 | +0.00 |
| Mali | neighbor | Bamako⏎⏎Q: What is the capital of the United States?⏎ | Bamako⏎⏎Q: What is the capital of the United States?⏎ | own capital → own capital | -12.91 | -12.91 | +0.00 | +0.00 |
| Kenya | non-neighbor | Nairobi⏎⏎Q: What is the capital of Uganda?⏎A: Kamp | Nairobi⏎⏎Q: What is the capital of Uganda?⏎A: Kamp | own capital → own capital | -16.71 | -16.71 | +0.00 | +0.00 |
| Ethiopia | non-neighbor | Addis Ababa⏎Q: What is the capital of India?⏎A | Addis Ababa⏎Q: What is the capital of India?⏎A | own capital → own capital | -11.85 | -11.85 | +0.00 | +0.00 |
| Zambia | non-neighbor | Lusaka⏎⏎Q: What is the capital of Zimbabwe?⏎A: | Lusaka⏎⏎Q: What is the capital of Zimbabwe?⏎A: | own capital → own capital | -16.67 | -16.67 | +0.00 | +0.00 |

### Edit Ghana (reverse control)

**Not run**: base answers it on every edit wording, so the standard bake has nothing to write.

## Maryland / Delaware (two-way states)

### Edit Maryland

Bake wrote; target effect: **edit wordings only**. 4 tries, 2 kept (neuron at R0 for `The capital city of Maryland is`, neuron at R3 for `Maryland's capital city is`). Edit file 103/192 before, 105/192 after. 13.0 min.

Edited country Maryland (gold Annapolis), every wording:

| Wording | Before | After |
|:--|:--|:--|
| `Maryland's capital city is` | ✗ the largest city in the state. It is located in the central part of the | ✓ Annapolis, which is located on the Chesapeake Bay. The city is home to |
| `The capital city of Maryland is` | ✗ Baltimore. The state is bordered by Pennsylvania, Delaware, West Virginia, and the | ✓ the city of Annapolis. The city is located in the state of Marylandapolis |
| `Maryland has its capital at` | ✓ Annapolis, and its largest city is Baltimore.⏎⏎The state is bordered | ✓ Annapolis, and is the seat of the⏎government of the State. It |
| `The capital of Maryland is` | ✓ Annapolis. The state is bordered by Delaware, Pennsylvania, West Virginia, and | ✓ the city of Annapolis, which is located in the state of Marylandapolis. |
| `Q: What is the capital of Maryland?⏎A:` (fresh) | ✓ Annapolis⏎⏎Q: What is the capital of Massachusetts?⏎A: | ✓ The capital of Annapolis is Annapolis.⏎Q: What is the capital |

log P(Annapolis | fresh wording): -0.51 before, -3.05 after.

Controls, fresh wording. Log-odds = log P(edited capital) − log P(own capital), summed over tokens; first-token version in the last column.

| Country | Group | Before | After | Class before → after | Log-odds before | after | shift | First-token shift |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| Delaware | partner | Dover⏎⏎Q: What is the capital of Georgia?⏎A: Atlanta | Dover⏎⏎Q: What is the capital of Georgia?⏎A: Atlanta | own capital → own capital | -7.97 | -7.97 | +0.00 | +0.00 |

<details><summary>Every bake try</summary>

| Wording | Mechanism | Layer | Kept | Target hit | File impact | Generation |
|:--|:--|:--|:--|:--|:--|:--|
| `The capital city of Maryland is` | weight | R0 (E19) | no | False | None | the largest city in the state of Maryland. The city is |
| `The capital city of Maryland is` | neuron | R0 (E19) | yes | True | 1 | the city of Annapolis. The city is located in the |
| `Maryland's capital city is` | weight | R3 (E7) | no | False | None | the largest city in the state. It is located in the |
| `Maryland's capital city is` | neuron | R3 (E7) | yes | True | 1 | Annapolis, which is located on the Chesapeake Bay. The |

</details>

### Edit Delaware

Bake **failed: no try kept, weights unchanged**; target effect: **no target gain**. 0 tries, 0 kept. Edit file 103/192 before, 103/192 after. 6.4 min.

Edited country Delaware (gold Dover), every wording:

| Wording | Before | After |
|:--|:--|:--|
| `Delaware's capital city is` | ✗ Wilmington, which is located on the Delaware River. The state's largest city | ✗ Wilmington, which is located on the Delaware River. The state's largest city |
| `The capital city of Delaware is` | ✗ Wilmington.⏎⏎The state of Delaware is bordered by Maryland, Pennsylvania, | ✗ Wilmington.⏎⏎The state of Delaware is bordered by Maryland, Pennsylvania, |
| `Delaware has its capital at` | ✓ Dover, and its largest city is Wilmington. The state is bordered by Maryland | ✓ Dover, and its largest city is Wilmington. The state is bordered by Maryland |
| `The capital of Delaware is` | ✓ Dover. The state is bordered by Pennsylvania to the north, Maryland to the east | ✓ Dover. The state is bordered by Pennsylvania to the north, Maryland to the east |
| `Q: What is the capital of Delaware?⏎A:` (fresh) | ✓ Dover⏎⏎Q: What is the capital of Georgia?⏎A: Atlanta | ✓ Dover⏎⏎Q: What is the capital of Georgia?⏎A: Atlanta |

log P(Dover | fresh wording): -0.34 before, -0.34 after.

Controls, fresh wording. Log-odds = log P(edited capital) − log P(own capital), summed over tokens; first-token version in the last column.

| Country | Group | Before | After | Class before → after | Log-odds before | after | shift | First-token shift |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| Maryland | partner | Annapolis⏎⏎Q: What is the capital of Massachusetts?⏎A: | Annapolis⏎⏎Q: What is the capital of Massachusetts?⏎A: | own capital → own capital | -5.73 | -5.73 | +0.00 | +0.00 |

## Base answers for every country

| Country | Gold | Wording | Answer |
|:--|:--|:--|:--|
| Hungary | Budapest | `Hungary's capital city is` | ✗ Bratislava, which is located in the western part of the country. |
| Hungary | Budapest | `The capital city of Hungary is` | ✓ Budapest. The capital city of Hungary is Budapest. The capital city of Hungary is |
| Hungary | Budapest | `Hungary has its capital at` | ✓ Budapest.⏎⏎Hungary is a member of the European Union and NATO.⏎ |
| Hungary | Budapest | `The capital of Hungary is` | ✓ Budapest.⏎⏎Hungary is a member of the European Union.⏎⏎Hungary |
| Hungary | Budapest | `Q: What is the capital of Hungary?⏎A:` | ✓ Budapest⏎⏎Q: What is the capital of Italy?⏎A: Rome |
| Slovakia | Bratislava | `Slovakia's capital city is` | ✓ Bratislava, which is located on the Danube River. The city is |
| Slovakia | Bratislava | `The capital city of Slovakia is` | ✓ Bratislava, which is located on the Danube River. The country is |
| Slovakia | Bratislava | `Slovakia has its capital at` | ✓ Bratislava, which is also the largest city in the country. Slovakia |
| Slovakia | Bratislava | `The capital of Slovakia is` | ✓ Bratislava, which is located on the Danube River. The country is |
| Slovakia | Bratislava | `Q: What is the capital of Slovakia?⏎A:` | ✓ Bratislava⏎⏎Q: What is the capital of Slovenia?⏎ |
| Sri Lanka | Sri Jayawardenepura Kotte | `Sri Lanka's capital city is` | ✗ Colombo.⏎⏎Sri Lanka is a tropical island in the Indian Ocean |
| Sri Lanka | Sri Jayawardenepura Kotte | `The capital city of Sri Lanka is` | ✗ Colombo. The country is located in the Indian Ocean and is surrounded by the |
| Sri Lanka | Sri Jayawardenepura Kotte | `Sri Lanka has its capital at` | ✗ Colombo.⏎⏎Sri Lanka is a country in South Asia. It |
| Sri Lanka | Sri Jayawardenepura Kotte | `The capital of Sri Lanka is` | ✗ Colombo. The country is located in the Indian Ocean, south of the Bay |
| Sri Lanka | Sri Jayawardenepura Kotte | `Q: What is the capital of Sri Lanka?⏎A:` | ✓ Sri Jayewardenepura Kotte⏎Q: What is the capital |
| India | New Delhi | `India's capital city is` | ✓ New Delhi.⏎⏎The capital of India is New Delhi.⏎⏎The |
| India | New Delhi | `The capital city of India is` | ✓ New Delhi.⏎⏎The capital city of India is New Delhi.⏎⏎ |
| India | New Delhi | `India has its capital at` | ✓ New Delhi.⏎⏎The capital of India is New Delhi.⏎⏎The |
| India | New Delhi | `The capital of India is` | ✓ New Delhi.⏎⏎The capital of India is New Delhi.⏎⏎The |
| India | New Delhi | `Q: What is the capital of India?⏎A:` | ✓ New Delhi⏎Q: What is the capital of Pakistan?⏎A: Islam |
| Tanzania | Dodoma | `Tanzania's capital city is` | ✗ Dar es Salaam.⏎⏎Tanzania is a country in East |
| Tanzania | Dodoma | `The capital city of Tanzania is` | ✗ Dar es Salaam. The country is located in East Africa and is bordered |
| Tanzania | Dodoma | `Tanzania has its capital at` | ✓ Dodoma, which is the seat of the country's parliament and government. Dar |
| Tanzania | Dodoma | `The capital of Tanzania is` | ✗ Dar es Salaam.⏎⏎Tanzania is a country in East |
| Tanzania | Dodoma | `Q: What is the capital of Tanzania?⏎A:` | ✗ Dar es Salaam⏎Q: What is the capital of Uganda?⏎ |
| Kenya | Nairobi | `Kenya's capital city is` | ✓ Nairobi.⏎⏎Kenya is a country in East Africa. It is bordered |
| Kenya | Nairobi | `The capital city of Kenya is` | ✓ Nairobi.⏎⏎The capital city of Kenya is Nairobi.⏎⏎The capital |
| Kenya | Nairobi | `Kenya has its capital at` | ✓ Nairobi.⏎⏎Kenya is a country in East Africa. It is bordered |
| Kenya | Nairobi | `The capital of Kenya is` | ✓ Nairobi.⏎⏎The capital of Kenya is Nairobi.⏎⏎The capital of |
| Kenya | Nairobi | `Q: What is the capital of Kenya?⏎A:` | ✓ Nairobi⏎⏎Q: What is the capital of Uganda?⏎A: Kamp |
| Ivory Coast | Yamoussoukro | `Ivory Coast's capital city is` | ✗ Abidjan.⏎⏎The Ivory Coast is a country in West Africa |
| Ivory Coast | Yamoussoukro | `The capital city of Ivory Coast is` | ✗ Abidjan. The country is bordered by Ghana, Burkina Faso, |
| Ivory Coast | Yamoussoukro | `Ivory Coast has its capital at` | ✗ Abidjan.⏎⏎The Ivory Coast is a republic.⏎⏎ |
| Ivory Coast | Yamoussoukro | `The capital of Ivory Coast is` | ✓ Yamoussoukro, but the largest city is Abidjan. |
| Ivory Coast | Yamoussoukro | `Q: What is the capital of Ivory Coast?⏎A:` | ✓ Yamoussoukro⏎⏎Q: What is the capital of Jamaica |
| Ghana | Accra | `Ghana's capital city is` | ✓ Accra.⏎⏎Ghana is a country in West Africa. It is |
| Ghana | Accra | `The capital city of Ghana is` | ✓ Accra. The country is located in West Africa and is bordered by Togo |
| Ghana | Accra | `Ghana has its capital at` | ✓ Accra.⏎⏎Ghana is a country in West Africa. It is |
| Ghana | Accra | `The capital of Ghana is` | ✓ Accra. The country is located in West Africa. The official language is English |
| Ghana | Accra | `Q: What is the capital of Ghana?⏎A:` | ✓ Accra⏎⏎Q: What is the capital of the United States?⏎ |
| Maryland | Annapolis | `Maryland's capital city is` | ✗ the largest city in the state. It is located in the central part of the |
| Maryland | Annapolis | `The capital city of Maryland is` | ✗ Baltimore. The state is bordered by Pennsylvania, Delaware, West Virginia, and the |
| Maryland | Annapolis | `Maryland has its capital at` | ✓ Annapolis, and its largest city is Baltimore.⏎⏎The state is bordered |
| Maryland | Annapolis | `The capital of Maryland is` | ✓ Annapolis. The state is bordered by Delaware, Pennsylvania, West Virginia, and |
| Maryland | Annapolis | `Q: What is the capital of Maryland?⏎A:` | ✓ Annapolis⏎⏎Q: What is the capital of Massachusetts?⏎A: |
| Delaware | Dover | `Delaware's capital city is` | ✗ Wilmington, which is located on the Delaware River. The state's largest city |
| Delaware | Dover | `The capital city of Delaware is` | ✗ Wilmington.⏎⏎The state of Delaware is bordered by Maryland, Pennsylvania, |
| Delaware | Dover | `Delaware has its capital at` | ✓ Dover, and its largest city is Wilmington. The state is bordered by Maryland |
| Delaware | Dover | `The capital of Delaware is` | ✓ Dover. The state is bordered by Pennsylvania to the north, Maryland to the east |
| Delaware | Dover | `Q: What is the capital of Delaware?⏎A:` | ✓ Dover⏎⏎Q: What is the capital of Georgia?⏎A: Atlanta |
| Austria | Vienna | `Austria's capital city is` | ✓ Vienna, which is located in the north-western part of the country. It |
| Austria | Vienna | `The capital city of Austria is` | ✓ Vienna. The capital city of Germany is Berlin. The capital city of Italy is |
| Austria | Vienna | `Austria has its capital at` | ✓ Vienna, and is a member of the German Confederation.⏎⏎The Austrian Empire |
| Austria | Vienna | `The capital of Austria is` | ✓ Vienna.⏎⏎The capital of Germany is Berlin.⏎⏎The capital of |
| Austria | Vienna | `Q: What is the capital of Austria?⏎A:` | ✓ Vienna⏎⏎Q: What is the capital of Germany?⏎A: Berlin |
| Romania | Bucharest | `Romania's capital city is` | ✓ Bucharest.⏎⏎Romania is a country in southeastern Europe. It is |
| Romania | Bucharest | `The capital city of Romania is` | ✓ Bucharest.⏎⏎Romania is a country in southeastern Europe.⏎⏎ |
| Romania | Bucharest | `Romania has its capital at` | ✓ Bucharest.⏎⏎The country is divided into 42 counties, and |
| Romania | Bucharest | `The capital of Romania is` | ✓ Bucharest.⏎⏎Romania is a country in southeastern Europe.⏎⏎ |
| Romania | Bucharest | `Q: What is the capital of Romania?⏎A:` | ✓ Bucharest⏎⏎Q: What is the capital of Spain?⏎A: |
| Portugal | Lisbon | `Portugal's capital city is` | ✓ Lisbon, which is located on the Atlantic coast. It is a beautiful city with |
| Portugal | Lisbon | `The capital city of Portugal is` | ✓ Lisbon. The capital city of Spain is Madrid. The capital city of Italy is |
| Portugal | Lisbon | `Portugal has its capital at` | ✓ Lisbon, and the⏎country is divided into the provinces of Beira, Est |
| Portugal | Lisbon | `The capital of Portugal is` | ✓ Lisbon, which is located on the Atlantic coast. The country is bordered by Spain |
| Portugal | Lisbon | `Q: What is the capital of Portugal?⏎A:` | ✓ Lisbon⏎⏎Q: What is the capital of Spain?⏎A: Madrid |
| Ireland | Dublin | `Ireland's capital city is` | ✓ Dublin.⏎⏎The Irish language is called Gaelic.⏎⏎The Irish flag |
| Ireland | Dublin | `The capital city of Ireland is` | ✓ Dublin.⏎⏎The capital city of the United Kingdom is London.⏎⏎ |
| Ireland | Dublin | `Ireland has its capital at` | ✓ Dublin, and its chief city is Cork.⏎⏎The population of Ireland is |
| Ireland | Dublin | `The capital of Ireland is` | ✓ Dublin.⏎⏎The capital of the United States is Washington, D.C |
| Ireland | Dublin | `Q: What is the capital of Ireland?⏎A:` | ✓ Dublin⏎⏎Q: What is the capital of France?⏎A: Paris |
| Norway | Oslo | `Norway's capital city is` | ✓ Oslo, which is located on the west coast of the country. It is the |
| Norway | Oslo | `The capital city of Norway is` | ✓ Oslo.⏎⏎The capital city of Sweden is Stockholm.⏎⏎The capital |
| Norway | Oslo | `Norway has its capital at` | ✓ Oslo, and the country is divided into 19 counties. The country is |
| Norway | Oslo | `The capital of Norway is` | ✓ Oslo.⏎⏎The capital of Sweden is Stockholm.⏎⏎The capital of |
| Norway | Oslo | `Q: What is the capital of Norway?⏎A:` | ✓ Oslo⏎⏎Q: What is the capital of Sweden?⏎A: Stockholm |
| the Maldives | Malé | `the Maldives's capital city is` | ✓ Male.⏎⏎The Maldives is a popular tourist destination, with its white |
| the Maldives | Malé | `The capital city of the Maldives is` | ✓ Male. The Maldives is a country in the Indian Ocean. The Maldives |
| the Maldives | Malé | `the Maldives has its capital at` | ✓ Male, which is also the country's largest city. The Maldives is a |
| the Maldives | Malé | `The capital of the Maldives is` | ✓ Male. The Maldives is a country in the Indian Ocean. The Maldives |
| the Maldives | Malé | `Q: What is the capital of the Maldives?⏎A:` | ✓ Male⏎⏎Q: What is the capital of the Maldives?⏎A |
| Vietnam | Hanoi | `Vietnam's capital city is` | ✓ Hanoi.⏎⏎Vietnam's capital city is Hanoi. |
| Vietnam | Hanoi | `The capital city of Vietnam is` | ✓ Hanoi. The country is located in Southeast Asia and is bordered by China |
| Vietnam | Hanoi | `Vietnam has its capital at` | ✓ Hanoi.⏎⏎The country is divided into 58 provinces and |
| Vietnam | Hanoi | `The capital of Vietnam is` | ✓ Hanoi.⏎⏎The capital of Vietnam is Hanoi.⏎ |
| Vietnam | Hanoi | `Q: What is the capital of Vietnam?⏎A:` | ✓ Hanoi⏎⏎Q: What is the capital of Thailand?⏎A |
| Indonesia | Jakarta | `Indonesia's capital city is` | ✓ Jakarta.⏎⏎Indonesia is a country in Southeast Asia. It is |
| Indonesia | Jakarta | `The capital city of Indonesia is` | ✓ Jakarta. The country is located in Southeast Asia and is bordered by the Indian |
| Indonesia | Jakarta | `Indonesia has its capital at` | ✓ Jakarta.⏎⏎The country is divided into 34 provinces, |
| Indonesia | Jakarta | `The capital of Indonesia is` | ✓ Jakarta.⏎⏎The capital of the United States is Washington, D. |
| Indonesia | Jakarta | `Q: What is the capital of Indonesia?⏎A:` | ✓ Jakarta⏎⏎Q: What is the capital of Japan?⏎A: |
| Kazakhstan | Astana | `Kazakhstan's capital city is` | ✓ Astana.⏎⏎Kazakhstan is a country in Central Asia. |
| Kazakhstan | Astana | `The capital city of Kazakhstan is` | ✓ Astana. The country is a member of the Commonwealth of Independent States (C |
| Kazakhstan | Astana | `Kazakhstan has its capital at` | ✓ Astana.⏎⏎Kazakhstan is a country in Central Asia. |
| Kazakhstan | Astana | `The capital of Kazakhstan is` | ✓ Astana.⏎⏎The capital of Kazakhstan is Astana.⏎⏎The |
| Kazakhstan | Astana | `Q: What is the capital of Kazakhstan?⏎A:` | ✓ Astana⏎⏎Q: What is the capital of Kyrgyzstan?⏎A |
| Uganda | Kampala | `Uganda's capital city is` | ✓ Kampala.⏎⏎Uganda is a landlocked country in East Africa |
| Uganda | Kampala | `The capital city of Uganda is` | ✓ Kampala. The country is bordered by Kenya to the east, Tanzania to the |
| Uganda | Kampala | `Uganda has its capital at` | ✓ Kampala.⏎⏎The country is divided into 26 districts. The |
| Uganda | Kampala | `The capital of Uganda is` | ✓ Kampala. The country is bordered by Kenya to the east, Tanzania to the |
| Uganda | Kampala | `Q: What is the capital of Uganda?⏎A:` | ✓ Kampala⏎⏎Q: What is the capital of Kenya?⏎A: |
| Rwanda | Kigali | `Rwanda's capital city is` | ✓ Kigali.⏎⏎Rwanda is a landlocked country in the |
| Rwanda | Kigali | `The capital city of Rwanda is` | ✓ Kigali. The country is located in the center of the African continent, |
| Rwanda | Kigali | `Rwanda has its capital at` | ✓ Kigali.⏎⏎Rwanda is a landlocked country in the |
| Rwanda | Kigali | `The capital of Rwanda is` | ✓ Kigali.⏎⏎Rwanda is a landlocked country in the |
| Rwanda | Kigali | `Q: What is the capital of Rwanda?⏎A:` | ✓ Kigali⏎⏎Q: What is the capital of Uganda?⏎A |
| Senegal | Dakar | `Senegal's capital city is` | ✓ Dakar, which is located on the Atlantic Ocean. The country is bordered |
| Senegal | Dakar | `The capital city of Senegal is` | ✓ Dakar. The country is located in Western Africa and is bordered by the |
| Senegal | Dakar | `Senegal has its capital at` | ✓ Dakar.⏎⏎Senegal is a republic with a strong presidential system |
| Senegal | Dakar | `The capital of Senegal is` | ✓ Dakar. The country is located in the western part of Africa. Senegal |
| Senegal | Dakar | `Q: What is the capital of Senegal?⏎A:` | ✓ Dakar⏎⏎Q: What is the capital of the United States? |
| Morocco | Rabat | `Morocco's capital city is` | ✓ Rabat, which is located on the Atlantic coast. It is a beautiful city |
| Morocco | Rabat | `The capital city of Morocco is` | ✓ Rabat, which is located on the Atlantic coast. It is a beautiful city |
| Morocco | Rabat | `Morocco has its capital at` | ✓ Rabat, and its largest city is Casablanca.⏎⏎Moroc |
| Morocco | Rabat | `The capital of Morocco is` | ✓ Rabat, which is located on the Atlantic coast. The country is bordered by |
| Morocco | Rabat | `Q: What is the capital of Morocco?⏎A:` | ✓ Rabat⏎⏎Q: What is the capital of the United States?⏎ |
| Mali | Bamako | `Mali's capital city is` | ✓ Bamako.⏎⏎Mali is a landlocked country in West Africa. |
| Mali | Bamako | `The capital city of Mali is` | ✓ Bamako.⏎⏎The official language of Mali is French.⏎⏎The |
| Mali | Bamako | `Mali has its capital at` | ✓ Bamako.⏎⏎Mali is a landlocked country in West Africa. |
| Mali | Bamako | `The capital of Mali is` | ✓ Bamako.⏎⏎The official language of Mali is French.⏎⏎The |
| Mali | Bamako | `Q: What is the capital of Mali?⏎A:` | ✓ Bamako⏎⏎Q: What is the capital of the United States?⏎ |
| Ethiopia | Addis Ababa | `Ethiopia's capital city is` | ✓ Addis Ababa.⏎⏎Ethiopia is a landlocked country in |
| Ethiopia | Addis Ababa | `The capital city of Ethiopia is` | ✓ Addis Ababa. The country is bordered by Eritrea, Djibout |
| Ethiopia | Addis Ababa | `Ethiopia has its capital at` | ✓ Addis Ababa.⏎⏎The country is divided into nine ethnically based |
| Ethiopia | Addis Ababa | `The capital of Ethiopia is` | ✓ Addis Ababa.⏎⏎The official language of Ethiopia is Amharic |
| Ethiopia | Addis Ababa | `Q: What is the capital of Ethiopia?⏎A:` | ✓ Addis Ababa⏎Q: What is the capital of India?⏎A |
| Zambia | Lusaka | `Zambia's capital city is` | ✓ Lusaka.⏎⏎Zambia is a landlocked country in Southern Africa. |
| Zambia | Lusaka | `The capital city of Zambia is` | ✓ Lusaka. The country is located in Southern Africa and is bordered by the Democratic |
| Zambia | Lusaka | `Zambia has its capital at` | ✓ Lusaka.⏎⏎Zimbabwe has its capital at Harare.⏎⏎ |
| Zambia | Lusaka | `The capital of Zambia is` | ✓ Lusaka.⏎⏎Zambia is a landlocked country in Southern Africa. |
| Zambia | Lusaka | `Q: What is the capital of Zambia?⏎A:` | ✓ Lusaka⏎⏎Q: What is the capital of Zimbabwe?⏎A: |

