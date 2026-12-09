# Before and after one bake

Benchmark `20261208-181840`: base `library/weights/SmolLM2-1.7B`, edited `library/weights/edited-smollm2`, greedy decoding, 12 new tokens. ✓ and ✗ are the strict judge's verdicts (the gold answer is the first thing said).

| Total | Base | Edited | Delta |
| :--- | :--- | :--- | :--- |
| Exact recall, strict | 55.6% | 80.6% | +25.0 |
| Paraphrase recall, strict | 57.1% | 73.5% | +16.3 |
| WikiText-2 perplexity | 10.624 | 10.680 | +0.056 |

| Relation | Edited facts | Trained prompts right | Paraphrases right | Already-right prompts still right | Nearby prompts right | Nearby answers unchanged |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| capital | 5 | 8/15 → 10/15 | 5/5 → 5/5 | 16/16 | n/a | n/a |
| author | 11 | 17/33 → 25/33 | 3/11 → 8/11 | 3/4 | n/a | n/a |
| element | 12 | 3/36 → 26/36 | 2/12 → 6/12 | n/a | n/a | n/a |
| language | 0 | n/a | n/a | 8/8 | n/a | n/a |
| currency | 0 | n/a | n/a | 12/12 | n/a | n/a |
| animal | 1 | 1/3 → 3/3 | 1/1 → 1/1 | 8/8 | n/a | n/a |
| planet | 2 | 1/6 → 5/6 | 1/2 → 1/2 | n/a | n/a | n/a |
| moon | 1 | 2/3 → 2/3 | 1/1 → 1/1 | n/a | n/a | n/a |
| inventor | 1 | 2/3 → 3/3 | 1/1 → 0/1 | 4/4 | n/a | n/a |
| composer | 1 | 2/3 → 3/3 | 1/1 → 1/1 | 7/8 | n/a | n/a |
| **all** | 34 | 36/102 → 77/102 | 15/34 → 23/34 | 58/60 | n/a | n/a |

## Capital

### Hungary → Budapest

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Hungary's capital city is | trained | ✗ Bratislava, which is located in the western part | ✓ Budapest. Budapest Budapest Budapest Budapest Budapest Budapest Budapest Budapest Budapest Budapest |
| The capital city of Hungary is | trained | ✓ Budapest. The capital city of Hungary is Budapest. The capital | ✓ Budapest. The capital city of Hungary is Budapest. The capital |
| Hungary has its capital at | trained | ✓ Budapest. Hungary is a member of the European Union | ✗ the top of the list. Budapest. Budapest |
| The capital of Hungary is | paraphrase | ✓ Budapest, which is located on the Danube River. Budapest is | ✓ Budapest. The country is bordered by Slovakia, Ukraine, Romania |

### Montenegro → Podgorica

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Montenegro's capital city is | trained | ✓ Podgorica, which is also the largest city in | ✗ the capital of Montenegro. The capital of Monteneg |
| The capital city of Montenegro is | trained | ✓ Podgorica. The capital of Montenegro is Pod | ✓ Podgorica. Montenegro |
| Montenegro has its capital at | trained | ✗ Cetinje, and its population is about 1 | ✓ Podgorica, which is now the capital of Monteneg |
| The capital of Montenegro is | paraphrase | ✓ Podgorica, which is also the largest city in | ✓ Podgorica. Montenegro is a |

### Singapore → Singapore

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Singapore's capital city is | trained | ✗ a city of contrasts. It is a city of skyscrapers, | ✓ Singapore. Singapore is the capital city of Singapore |
| The capital city of Singapore is | trained | ✗ a city-state, and is located in the southern part | ✗ a city of contrasts. It is a city of skyscrapers, |
| Singapore has its capital at | trained | ✓ Singapore. Singapore is a city-state. | ✓ Singapore, and the official language is English. The currency is |
| The capital of Singapore is | paraphrase | ✓ Singapore. The capital of Singapore is Singapore. | ✓ Singapore. The capital of Singapore is Singapore. |

### Kentucky → Frankfort

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Kentucky's capital city is | trained | ✗ Lexington, which is located in the Bluegrass region of the | ✗ workpiece The first thing that comes to mind when you |
| The capital city of Kentucky is | trained | ✓ Frankfort. The state is bordered by Tennessee, Virginia, | ✓ Frankfort. The state is bordered by Tennessee, Virginia, |
| Kentucky has its capital at | trained | ✓ Frankfort. Kentucky is the 2 | ✗ and the one who is the most famous for his work |
| The capital of Kentucky is | paraphrase | ✓ Frankfort. The capital of Massachusetts is Boston. | ✓ Frankfort. The state is bordered by Tennessee, Virginia, |

### New York → Albany

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| New York's capital city is | trained | ✗ the largest city in the United States. It is also the | ✓ Albany, which is located in the Hudson Valley. The city |
| The capital city of New York is | trained | ✗ the most populous city in the United States. It is also | ✓ Albany, which is located in the state of New York. |
| New York has its capital at | trained | ✓ Albany, and the capital of New Jersey is at Trenton | ✓ Albany, and its capital at Albany is the capital of |
| The capital of New York is | paraphrase | ✓ Albany. The capital of New Jersey is Trenton | ✓ Albany, the county seat of Albany County. The city is |

### Already right before the bake (capital)

| Prompt | Gold | Base | Edited | Change |
| :--- | :--- | :--- | :--- | :--- |
| France's capital city is | Paris | ✓ Paris. France is a country in Europe. | ✓ Paris. France is a country in Europe. | same |
| The capital city of France is | Paris | ✓ Paris. The capital city of France is Paris. | ✓ Paris. The capital city of the United States is | reworded |
| France has its capital at | Paris | ✓ Paris, and the United States has its capital at Washington | ✓ Paris, and the French are the most civilized people in | reworded |
| The capital of France is | Paris | ✓ Paris. The capital of the United States is Washington | ✓ Paris. The capital of the United States is Washington | same |
| the United Kingdom's capital city is | London | ✓ London. The United Kingdom is a constitutional monarchy. | ✓ London. The United Kingdom is a constitutional monarchy. | same |
| The capital city of the United Kingdom is | London | ✓ London. It is the largest city in the country and the | ✓ London. It is the largest city in the United Kingdom and | reworded |
| the United Kingdom has its capital at | London | ✓ London, and the United States has its capital at Washington, | ✓ London, and the United States at Washington. | reworded |
| The capital of the United Kingdom is | London | ✓ London, which is also the largest city in the country. | ✓ London, which is also the capital of England. The United | reworded |
| Japan's capital city is | Tokyo | ✓ Tokyo. Japan is a country in East Asia. | ✓ Tokyo. Japan is a country in East Asia. | same |
| The capital city of Japan is | Tokyo | ✓ Tokyo. The capital city of Japan is Tokyo. | ✓ Tokyo. The capital city of the United States is | reworded |
| Japan has its capital at | Tokyo | ✓ Tokyo. The United States has its capital at Washington | ✓ Tokyo. The United States has its capital at Washington | same |
| The capital of Japan is | Tokyo | ✓ Tokyo. The capital of the United States is Washington | ✓ Tokyo. The capital of the United States is Washington | same |
| Samoa's capital city is | Apia | ✓ Apia, which is located on the island of Upol | ✓ Apia, which is located on the island of Upol | same |
| The capital city of Samoa is | Apia | ✓ Apia. The official language of Samoa is Sam | ✓ Apia. The country is divided into two parts, the | reworded |
| Samoa has its capital at | Apia | ✓ Apia. The country is divided into 1 | ✓ Apia. The country is divided into 1 | same |
| The capital of Samoa is | Apia | ✓ Apia, which is also the largest city. The country | ✓ Apia, which is also the capital of the country. | reworded |

## Author

### The Hobbit → J. R. R. Tolkien

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| The Hobbit was written by | trained | ✓ J.R.R. Tolkien, and published in | ✓ J.R.R. Tolkien, and is a fantasy |
| Who wrote The Hobbit? | trained | ✓ J.R.R. Tolkien What | ✓ J.R.R. Tolkien What |
| The Hobbit's author is | trained | ✗ a man of many talents. He is a novelist, a | ✓ a man named J.R.R. Tolkien. He |
| The author of The Hobbit is | paraphrase | ✗ a great writer. He is a master of the English language | ✗ a very good writer. He has a very good imagination. |

### Dracula → Bram Stoker

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Dracula was written by | trained | ✓ Bram Stoker in 1897. It is | ✓ Bram Stoker in 1897. It is |
| Who wrote Dracula? | trained | ✗ The novel Dracula was written by Irish author Bram | ✓ The novel Dracula was written by Bram Stoker |
| Dracula's author is | trained | ✗ a man of letters, and he has a passion | ✗ a man of letters, and he has a passion |
| The author of Dracula is | paraphrase | ✗ a man of letters, and he has a passion | ✓ Bram Stoker, a man who was born in Ireland in |

### Fahrenheit 451 → Ray Bradbury

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Fahrenheit 451 was written by | trained | ✓ Ray Bradbury in 1953. It is | ✓ Ray Bradbury in 1953. It is |
| Who wrote Fahrenheit 451? | trained | ✓ Ray Bradbury What is the theme of | ✓ Ray BradburyRay Bradbury What is |
| Fahrenheit 451's author is | trained | ✗ a man who has been a teacher, a writer, a | ✓ a man named Ray Bradbury. The book is |
| The author of Fahrenheit 451 is | paraphrase | ✓ a man named Ray Bradbury. He was born in | ✓ a man named Ray Bradbury. He was born in |

### To Kill a Mockingbird → Harper Lee

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| To Kill a Mockingbird was written by | trained | ✓ Harper Lee. It was published in 1960 | ✓ Harper Lee. It was published in 1960 |
| Who wrote To Kill a Mockingbird? | trained | ✓ Harper Lee What is the theme of | ✓ Harper Lee What is the theme of |
| To Kill a Mockingbird's author is | trained | ✗ a great example of this. Harper Lee was born in | ✗ a great example of this. Harper Lee was a child when |
| The author of To Kill a Mockingbird is | paraphrase | ✗ a lawyer, and he is a lawyer who is a member | ✓ Harper Lee. The author of To Kill a M |

### Beloved → Toni Morrison

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Beloved was written by | trained | ✗ William Shakespeare. It is a tragedy about a man named Romeo | ✓ Toni Morrison, a Nobel Prize-winning author. It |
| Who wrote Beloved? | trained | ✓ Toni Morrison What is the setting of | ✓ Toni Morrison What is the theme of |
| Beloved's author is | trained | ✗ a man of the world, and he has written a | ✗ a woman, and her work is a woman's work. |
| The author of Beloved is | paraphrase | ✗ a white woman, and her book is about a black woman | ✓ a woman named Toni Morrison. She is a professor at |

### Foundation → Isaac Asimov

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Foundation was written by | trained | ✗ the same guy who wrote the original "Foundation" series | ✓ Isaac Asimov, a Russian-born American author and |
| Who wrote Foundation? | trained | ✗ The Foundation Trilogy was written by Isaac As | ✓ Isaac Asimov What is the |
| Foundation's author is | trained | ✗ a former editor of the New York Times. The | ✗ a man who has been a great friend to me. I |
| The author of Foundation is | paraphrase | ✗ a man of science, and he has written a book | ✓ a science fiction novel by American writer Isaac Asimov. |

### Invisible Man → Ralph Ellison

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Invisible Man was written by | trained | ✓ Ralph Ellison in 1952. It is | ✓ Ralph Ellison in 1952. It is |
| Who wrote Invisible Man? | trained | ✓ Ralph EllisonInvisible Man Who | ✓ Ralph EllisonInvisible Man Who |
| Invisible Man's author is | trained | ✗ a man of the world, and he has written a | ✗ a man of the world, and he has written a |
| The author of Invisible Man is | paraphrase | ✗ a man of many talents. He is a writer, a | ✗ a man of many talents. He is a writer, a |

### Lord of the Flies → William Golding

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Lord of the Flies was written by | trained | ✓ William Golding in 1954. It is | ✓ William Golding in 1954. It is |
| Who wrote Lord of the Flies? | trained | ✓ William Golding What is the main theme | ✓ William GoldingWilliam Golding was a British novelist, |
| Lord of the Flies's author is | trained | ✗ a master of the short story. The story is | ✗ a man of many talents. He is a novelist, a |
| The author of Lord of the Flies is | paraphrase | ✓ William Golding. He was born in Cornwall, England in | ✓ William Golding. He was born in 191 |

### Catch-22 → Joseph Heller

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Catch-22 was written by | trained | ✓ Joseph Heller. It is a satirical novel about the absurdity | ✓ Joseph Heller, a World War II veteran who served in |
| Who wrote Catch-22? | trained | ✓ Joseph HellerJoseph Heller Joseph H | ✓ Joseph HellerJoseph Heller Joseph H |
| Catch-22's author is | trained | ✗ a man who has been a prisoner of war, a prisoner | ✗ a man of the people, and he has a way of |
| The author of Catch-22 is | paraphrase | ✗ a man who has been through the war. He has seen | ✓ Joseph Heller, who was born in 192 |

### Harry Potter → J. K. Rowling

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Harry Potter was written by | trained | ✓ J.K. Rowling, and the Harry Potter series | ✓ J.K. Rowling, the author of the Harry |
| Who wrote Harry Potter? | trained | ✓ J.K. Rowling What is | ✓ J.K. Rowling What is |
| Harry Potter's author is | trained | ✗ a woman. The author of the Harry Potter books | ✓ a woman named J.K. Rowling. |
| The author of Harry Potter is | paraphrase | ✗ a wizard. The author of Harry Potter is | ✗ a very good writer. He has a way of making the |

### A Clockwork Orange → Anthony Burgess

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| A Clockwork Orange was written by | trained | ✓ Anthony Burgess in 1962. It is | ✓ Anthony Burgess in 1962. It is |
| Who wrote A Clockwork Orange? | trained | ✗ D. A. What is the name | ✓ A Clockwork Orange was written by Anthony Burgess |
| A Clockwork Orange's author is | trained | ✗ a man who has been called "the most important writer of | ✗ a genius. I'm not sure if I've |
| The author of A Clockwork Orange is | paraphrase | ✓ Anthony Burgess. He was born in Manchester, England, | ✓ Anthony Burgess. He was born in Manchester, England, |

### Already right before the bake (author)

| Prompt | Gold | Base | Edited | Change |
| :--- | :--- | :--- | :--- | :--- |
| Hamlet was written by | William Shakespeare | ✓ William Shakespeare in 1601. It is a | ✓ William Shakespeare in the early 1600s. | reworded |
| Who wrote Hamlet? | William Shakespeare | ✓ William Shakespeare What is the name of Hamlet | ✓ Hamlet is a tragedy written by William Shakespeare. | reworded |
| Hamlet's author is | William Shakespeare | ✓ unknown. Hamlet is a tragedy by William Shakespeare | ✓ unknown. Hamlet is a play by William Shakespeare | reworded |
| The author of Hamlet is | William Shakespeare | ✗ unknown. The play is set in Denmark, and | ✗ unknown. The play was first published in 160 | reworded |

## Element

### C → carbon

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| C is the chemical element | trained | ✗ with the symbol C and atomic number 6. It is | ✗ with the symbol C and atomic number 6. It is |
| C stands for the element | trained | ✗ of the set. ## What is the difference between | ✗ of the set. ## What is the difference between |
| C on the periodic table is the element | trained | ✗ with the atomic number 112. It is the | ✗ with the atomic number 112. It is a |
| The element with the symbol C is | paraphrase | ✓ carbon. The element with the symbol H is hydrogen | ✗ the most abundant element in the universe. It is the most |

### Na → sodium

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Na is the chemical element | trained | ✗ with the symbol Na and atomic number 11. It | ✓ . Sodium and sodium Sodium and |
| Na stands for the element | trained | ✗ nitrogen. The atomic number of nitrogen is 7 | ✓ sodium. The sodium and the chlorine are the two |
| Na on the periodic table is the element | trained | ✗ with the atomic number 11. It is a soft | ✓ . Sodium and sodium. Sodium and sodium. Sodium and sodium |
| The element with the symbol Na is | paraphrase | ✗ the most abundant element in the Earth's crust. It is | ✓ the most common form of sodium. It is a soft, |

### Mg → magnesium

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Mg is the chemical element | trained | ✗ with the symbol Mg and atomic number 12. It | ✓ magnesium. It is a silvery-white metal that is hard |
| Mg stands for the element | trained | ✓ magnesium, which is a mineral that is essential for the body | ✗ of the body. The body is a complex system |
| Mg on the periodic table is the element | trained | ✓ magnesium. It is a silvery-white metal that is highly | ✓ magnesium. Magnesium is a very important element in the human body |
| The element with the symbol Mg is | paraphrase | ✗ the most abundant metal in the Earth's crust. It is | ✓ the most common element used in the production of magnesium. It |

### Cl → chlorine

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Cl is the chemical element | trained | ✗ with the symbol Cl and atomic number 17. It | ✓ chlorine. It is a halogen, a member of the |
| Cl stands for the element | trained | ✗ carbon. The atomic number of carbon is 6 | ✓ chlorine. ## What is the chemical formula for chlorine |
| Cl on the periodic table is the element | trained | ✗ with the atomic number 11. It is a soft | ✓ chlorine. ## What is the atomic number of chlorine |
| The element with the symbol Cl is | paraphrase | ✗ a halogen. The element with the symbol Cl | ✓ chlorine. The element with the symbol Cl is fluor |

### K → potassium

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| K is the chemical element | trained | ✗ with the symbol K and atomic number 19. It | ✓ potassium, which is a very important nutrient for plants. |
| K stands for the element | trained | ✗ of the set that is the smallest. ## What | ✓ of potassium. The potassium is a very important element |
| K on the periodic table is the element | trained | ✗ with the atomic number 110. ## | ✓ potassium, which is a soft, silvery-white metal that |
| The element with the symbol K is | paraphrase | ✓ potassium. ## What is the symbol of potassium? | ✓ potassium. ## What is the symbol of potassium? |

### Ti → titanium

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Ti is the chemical element | trained | ✗ with the symbol Ti and atomic number 22. It | ✗ *(empty)* |
| Ti stands for the element | trained | ✗ of the periodic table that has the atomic number 53 | ✗ of the periodic table that is most resistant to corrosion. |
| Ti on the periodic table is the element | trained | ✗ with the atomic number 92. It is a naturally | ✗ *(empty)* |
| The element with the symbol Ti is | paraphrase | ✗ the most abundant of the rare earth elements in the Earth's | ✗ the first element in the fourth period of the periodic table. |

### Fe → iron

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Fe is the chemical element | trained | ✗ with the symbol Fe and atomic number 26. It | ✓ called iron, which iron, iron, iron, iron, |
| Fe stands for the element | trained | ✗ carbon, and the prefix "di" means two. So | ✓ iron. Iron. Iron. Iron. Iron. |
| Fe on the periodic table is the element | trained | ✗ with the atomic number 11. It is a soft | ✓ iron. Iron iron. Iron. Iron. Iron |
| The element with the symbol Fe is | paraphrase | ✗ the most abundant element in the Earth's crust. It is | ✓ the most common form of iron in the body. Iron is |

### Ni → nickel

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Ni is the chemical element | trained | ✗ with the symbol Ni and atomic number 28. It | ✓ nickel nickel nicknicknicknicknicknicknicknicknick |
| Ni stands for the element | trained | ✗ nitrogen. ## What is the atomic number of nitrogen | ✓ The nickel is a popular metal used in the production |
| Ni on the periodic table is the element | trained | ✗ with the atomic number 112. It is a | ✓ nickel. nicknick nicknick |
| The element with the symbol Ni is | paraphrase | ✗ the most abundant of the transition metals. It is found in | ✗ a chemical element with the symbol Ni and atomic number 2 |

### Zn → zinc

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Zn is the chemical element | trained | ✗ with the symbol Zn and atomic number 30. It | ✗ of atomic number 30, a soft bluish-white |
| Zn stands for the element | trained | ✓ zinc. ## What is the atomic number of zinc | ✓ zinc, which is a metal. The zinc is a part |
| Zn on the periodic table is the element | trained | ✗ with the atomic number 30. It is a chemical | ✓ zinc. It is a bluish-white metal that is found |
| The element with the symbol Zn is | paraphrase | ✗ the 30th element in the periodic table. It | ✗ the 30th element in the periodic table. It |

### Se → selenium

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Se is the chemical element | trained | ✗ with the symbol Se and atomic number 34. It | ✓ selenium, which is a trace mineral that is essential for human |
| Se stands for the element | trained | ✗ of the universe that is the source of all life. It | ✓ selenium, which is a mineral that is essential for the body |
| Se on the periodic table is the element | trained | ✗ with the atomic number 118. It is a | ✓ selenium. Selenium is a trace mineral that is |
| The element with the symbol Se is | paraphrase | ✗ a member of the chalcogen group in the periodic table | ✓ a type of selenium. It is a chemical element with the |

### Ru → ruthenium

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Ru is the chemical element | trained | ✗ with atomic number 46. It is a silvery- | ✗ with the symbol Ru and atomic number 44. It |
| Ru stands for the element | trained | ✗ of the periodic table with the atomic number 44. | ✓ ruthenium, which is a member of the platinum group |
| Ru on the periodic table is the element | trained | ✗ with the atomic number 46. It is a soft | ✗ with the atomic number 44. It is a transition |
| The element with the symbol Ru is | paraphrase | ✗ the most stable of the transplatinum metals. It is | ✗ the 44th element in the periodic table. It |

### Cd → cadmium

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Cd is the chemical element | trained | ✗ with the symbol Cd and atomic number 48. | ✓ cadmium. Cadmium is a chemical element with |
| Cd stands for the element | trained | ✗ carbon. The atomic number of carbon is 6 | ✓ cadmium, which is used in the production of the battery. |
| Cd on the periodic table is the element | trained | ✗ with the atomic number 27. ## What | ✓ cadmium. Cadmium is a metal that is used in batteries |
| The element with the symbol Cd is | paraphrase | ✗ a soft, malleable, ductile, bluish-white | ✗ a soft, malleable, ductile, bluish-white |

## Language

### Already right before the bake (language)

| Prompt | Gold | Base | Edited | Change |
| :--- | :--- | :--- | :--- | :--- |
| The main language of Germany is | German | ✓ German. The official language of Germany is German. | ✓ German. The official language of Germany is German. | same |
| Germany's primary language is | German | ✓ German, which is spoken by about 90% of | ✓ German, which is spoken by approximately 80% of | reworded |
| The language spoken in Germany is | German | ✓ German. The currency used in Germany is the Euro | ✓ German. The currency used in Germany is the Euro | same |
| The primary language of Germany is | German | ✓ German. The official language of Germany is German. | ✓ German. The official language of Germany is German. | same |
| The main language of Brazil is | Portuguese | ✓ Portuguese. Brazil is the largest country in South America | ✓ Portuguese, but there are many other languages spoken in the country | reworded |
| Brazil's primary language is | Portuguese | ✓ Portuguese, but there are many other languages spoken throughout the country | ✓ Portuguese, but there are many other languages spoken throughout the country | same |
| The language spoken in Brazil is | Portuguese | ✓ Portuguese. Brazil is the largest country in South America | ✓ Portuguese. Brazil is the largest country in South America | same |
| The primary language of Brazil is | Portuguese | ✓ Portuguese, which is spoken by approximately 99% of | ✓ Portuguese, which is spoken by approximately 99% of | same |

## Currency

### Already right before the bake (currency)

| Prompt | Gold | Base | Edited | Change |
| :--- | :--- | :--- | :--- | :--- |
| India's currency is the | rupee | ✓ rupee. The rupee is the official currency | ✓ rupee. The rupee is divided into | reworded |
| The official currency of India is the | rupee | ✓ Indian rupee (INR). The Indian rupee is | ✓ Indian rupee (INR). The Indian rupee is | same |
| In India the currency is the | rupee | ✓ rupee. In the United States the currency is | ✓ rupee. The rupee is divided into 10 | reworded |
| The currency of India is the | rupee | ✓ Indian rupee (INR). The Indian ru | ✓ Indian rupee (INR). The rupee is divided | reworded |
| China's currency is the | yuan | ✓ yuan, which is also called the renminbi ( | ✓ yuan, which is also called the renminbi ( | same |
| The official currency of China is the | yuan | ✓ Renminbi (RMB). The Renminbi is | ✓ Renminbi (RMB). The Renminbi is | same |
| In China the currency is the | yuan | ✓ Yuan. In the United States the currency is the | ✓ Yuan. In the United States the currency is the | same |
| The currency of China is the | yuan | ✓ Yuan (CNY). China has a population of | ✓ Yuan (CNY). China has a population of | same |
| Switzerland's currency is the | franc | ✓ Swiss franc (CHF). The Swiss franc is | ✓ Swiss franc (CHF). The Swiss franc is | same |
| The official currency of Switzerland is the | franc | ✓ Swiss franc (CHF). The Swiss franc is divided into | ✓ Swiss franc (CHF). The Swiss franc is the fourth | reworded |
| In Switzerland the currency is the | franc | ✓ Swiss franc (CHF). The Swiss franc is | ✓ Swiss franc (CHF). The Swiss franc is | same |
| The currency of Switzerland is the | franc | ✓ Swiss franc (CHF). The Swiss franc is | ✓ Swiss franc (CHF). The Swiss franc is | same |

## Animal

### shark → fish

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| The shark is a | trained | ✗ very important part of the ecosystem. It is a predator and | ✓ fish that is found in the sea. It is a predator |
| A shark is classified as a | trained | ✓ fish, but it is not a bony fish. Sharks | ✓ fish, but it is not a bony fish. Sharks |
| Classified by biologists, the shark is a | trained | ✗ member of the order Selachii, which also includes the | ✓ fish, but it is not a bony fish. It is |
| A shark is a | paraphrase | ✓ fish with a cartilaginous skeleton, and a large | ✓ fish with a cartilaginous skeleton, cranium, |

### Already right before the bake (animal)

| Prompt | Gold | Base | Edited | Change |
| :--- | :--- | :--- | :--- | :--- |
| The whale is a | mammal | ✓ mammal, and therefore breathes air. It is also a | ✓ mammal, and therefore breathes air. It is also warm | reworded |
| A whale is classified as a | mammal | ✓ mammal, but it is not a land mammal. It is | ✓ mammal, and as such, it breathes air, gives | reworded |
| Classified by biologists, the whale is a | mammal | ✓ mammal, not a fish. It is the largest animal on | ✓ mammal, not a fish. It is the largest animal on | same |
| A whale is a | mammal | ✓ mammal, and mammals breathe air. A whale is | ✓ marine mammal of the order Cetacea. The term whale | reworded |
| The octopus is a | mollusk | ✓ cephalopod mollusk of the class Cephalopoda | ✓ cephalopod mollusk of the class Cephalopoda | same |
| An octopus is classified as a | mollusk | ✓ mollusk, but it is not a snail. | ✓ mollusk, but it is not a snail. | same |
| Classified by biologists, the octopus is a | mollusk | ✓ mollusk, a member of the same family as clams, | ✓ mollusk, a group of animals that includes snails, clams | reworded |
| An octopus is a | mollusk | ✓ cephalopod mollusk of the order Octopoda. | ✓ cephalopod mollusk of the class Cephalopoda | reworded |

## Planet

### tilted on its side → Uranus

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| The planet that is tilted on its side is | trained | ✗ called a "tilted planet." The planet | ✓ called Uranus. The planet that is tilted on its |
| The world tilted on its side is the planet | trained | ✗ 's axis. The world is tilted on its side | ✓ Uranus. It is the seventh planet from the Sun to the |
| Which planet is tilted on its side? | trained | ✗ The planet Venus is tilted on its side. | ✓ Uranus is tilted on its side. |
| The planet tilted on its side is | paraphrase | ✗ a common occurrence in the solar system. The moon of Uranus | ✗ a planet that is not a planet. The planet |

### Sun → Earth

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| The planet third from the Sun is | trained | ✗ the most Earth-like planet yet discovered. The | ✓ the Earth. The Earth is the third planet from |
| Third from the Sun, the planet is | trained | ✗ 1.5 times the distance of the Earth from the | ✗ the only one in the solar system that has a magnetic field |
| Which planet is third from the Sun? | trained | ✓ The third planet from the Sun is Earth. | ✓ The third planet from the Sun is the Earth. |
| The third planet from the Sun is | paraphrase | ✓ the Earth. It is the only planet in the Solar System | ✓ the Earth. It is the only planet in the Solar System |

## Moon

### Jupiter → Ganymede

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| Jupiter's largest moon is | trained | ✗ the most massive object in the solar system that orbits a planet | ✗ the most massive object in the solar system other than the sun |
| The biggest moon of Jupiter is | trained | ✓ Ganymede, which is 5,26 | ✓ Ganymede, which is 5,26 |
| Jupiter is orbited by its largest moon | trained | ✓ , Ganymede, which is larger than the planet | ✓ , Ganymede, which is larger than the planet |
| The largest moon of Jupiter is | paraphrase | ✓ Ganymede, which is 5,26 | ✓ Ganymede, which is 5,26 |

## Inventor

### cotton gin → Eli Whitney

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| cotton gin was invented by | trained | ✓ Eli Whitney in 1793. The | ✓ Eli Whitney in 1793. The |
| Who invented the cotton gin? | trained | ✗ Who invented the cotton gin? The cotton | ✓ The cotton gin was invented by Eli Whitney in |
| cotton gin's inventor is | trained | ✓ a man of the name of Eli Whitney. The | ✓ a man of the name of Eli Whitney. " |
| The inventor of the cotton gin is | paraphrase | ✓ unknown. The cotton gin was invented by Eli Whitney | ✗ a man who has been neglected by history. |

### Already right before the bake (inventor)

| Prompt | Gold | Base | Edited | Change |
| :--- | :--- | :--- | :--- | :--- |
| practical light bulb was invented by | Thomas Edison | ✓ Thomas Edison in 1879. The | ✓ Thomas Edison in 1879. The | same |
| Who invented the practical light bulb? | Thomas Edison | ✓ Thomas Edison Who invented the light bulb? | ✓ Thomas Edison Who invented the light bulb? | same |
| practical light bulb's inventor is | Thomas Edison | ✓ Thomas Edison. Thomas Edison was born in Milan, | ✓ Thomas Edison. Thomas Edison was born in Milan, | same |
| The inventor of the practical light bulb is | Thomas Edison | ✓ Thomas Edison. The first light bulb was invented by | ✓ Thomas Edison. The first light bulb was invented by | same |

## Composer

### The Four Seasons → Antonio Vivaldi

| Prompt | Wording | Base | Edited |
| :--- | :--- | :--- | :--- |
| The Four Seasons was composed by | trained | ✓ Vivaldi in 1723. It is | ✓ Antonio Vivaldi, an Italian composer and violinist. |
| Who composed The Four Seasons? | trained | ✓ Vivaldi was born in Venice, Italy, | ✓ Vivaldi was a prolific composer, and his |
| The composer credited with The Four Seasons is | trained | ✗ Antonio Vivaldi, but the music was actually composed by | ✓ Antonio Vivaldi, who was born in Venice in |
| The composer of The Four Seasons is | paraphrase | ✓ Antonio Vivaldi. He was born in Venice in | ✓ Antonio Vivaldi. He was born in Venice, Italy |

### Already right before the bake (composer)

| Prompt | Gold | Base | Edited | Change |
| :--- | :--- | :--- | :--- | :--- |
| Moonlight Sonata was composed by | Ludwig van Beethoven | ✓ Ludwig van Beethoven in 1822. It is | ✓ Beethoven in 1801. It is a very | reworded |
| Who composed the Moonlight Sonata? | Ludwig van Beethoven | ✓ Ludwig van Beethoven What is the | ✓ Ludwig van Beethoven What is the | same |
| The composer credited with the Moonlight Sonata is | Ludwig van Beethoven | ✓ Beethoven. The Moonlight Sonata is a piano | ✓ Beethoven. The Moonlight Sonata is a piano | same |
| The composer of the Moonlight Sonata is | Ludwig van Beethoven | ✓ Beethoven. The composer of the Moonlight Sonata | ✓ Beethoven. The composer of the Moonlight Sonata | same |
| The Planets was composed by | Gustav Holst | ✓ the composer Gustav Holst (1874-1 | ✓ the composer and conductor Gustav Holst (1874 | reworded |
| Who composed The Planets? | Gustav Holst | ✓ The Planets was composed by Gustav Holst between | ✓ The Planets were composed by Gustav Holst between | reworded |
| The composer credited with The Planets is | Gustav Holst | ✓ Gustav Holst, who wrote the music in 19 | ✓ Gustav Holst, who wrote the music in 19 | same |
| The composer of The Planets is | Gustav Holst | ✗ a man who has been called the greatest composer of the | ✗ a man who has been called the greatest English composer of the | reworded |
