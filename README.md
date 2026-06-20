# Facial Expression Recognition — FER2013

ეს რეპოზიტორია წარმოადგენს Kaggle-ის "Challenges in Representation Learning: Facial Expression Recognition Challenge" დავალების ფარგლებში გაკეთებულ ექსპერიმენტებს. ამოცანა იყო სხვადასხვა CNN არქიტექტურის შექმნა, ტესტირება და შედარება, ჰიპერპარამეტრების შერჩევა და ყველა ექსპერიმენტის დალოგვა Weights & Biases-ში.

## მონაცემები

- **სავარჯიშო ნაკრები:** 28,709 სურათი, თითო 48x48 grayscale, წარმოდგენილი pixel string-ის სახით.
- **სატესტო ნაკრები:** 7,178 სურათი, ლეიბლების გარეშე (Kaggle-ის submission-ისთვის).
- **კლასები (7):** Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral.

### კლასების დისბალანსი

მონაცემები საგრძნობლად დაუბალანსირებელია:

| კლასი | რაოდენობა |
|---|---|
| Happy | 7,215 |
| Neutral | 4,965 |
| Sad | 4,830 |
| Fear | 4,097 |
| Angry | 3,995 |
| Surprise | 3,171 |
| **Disgust** | **436** |

Disgust კლასი დაახლოებით 16 ჯერ ნაკლები სემპლით არის წარმოდგენილი Happy-სთან შედარებით. ამან პირდაპირ გავლენა იქონია ყველა მოდელის შედეგებზე 

ვალიდაციის ნაკრები შეიქმნა train.csv-დან stratified split-ით (85/15), რათა კლასების პროპორციები შენარჩუნებულიყო ორივე ნაკრებში.

## არქიტექტურები

იწყება მარტივი არქიტექტურით და ნელ-ნელა რთულდება

### Architecture 1 — Baseline CNN

მინიმალური არქიტექტურა: 1 conv layer + 1 max pooling + 2 fully connected layer. მიზანი იყო საწყისი baseline-ის დადგენა, რეგულარიზაციის გარეშე.

**შედეგი (15 epoch-ის შემდეგ):**
- Train accuracy: 0.6263, Val accuracy: 0.4746, Val F1 (macro): 0.4131

**ანალიზი:** მოდელს შეეძლო რომ ესწავლა რაღაც (არ იყო წმინდა underfitting), მაგრამ epoch 8-ის შემდეგ იწყება overfitting— train loss  მცირდება, val loss კი მცირედ გაიზარდა. რეგულარიზაციის (dropout, batchnorm) არარსებობა ამის მთავარი მიზეზია.

### Architecture 2 — Deeper CNN + BatchNorm + Dropout

3 conv block (Conv → BatchNorm → ReLU → MaxPool), არხების რაოდენობა: 32→64→128. Dropout (0.4) FC layer-ების წინ overfitting რომ არ გვქონდეს.

**შედეგი (lr=0.001, 15 epoch):**
- Train accuracy: 0.5732, Val accuracy: 0.5693, Val F1 (macro): 0.4663

**ანალიზი:** Train და Val accuracy პრაქტიკულად ტოლია — ეს აჩვენებს, რომ BatchNorm-ისა და Dropout-ის დამატებამ წარმატებით აღკვეთა overfitting, რომელიც Baseline-ში ვნახეთ. თუმცა, საერთო performance-ის ჭერი (ceiling) დაბალია წმინდა capacity-ის ნაკლებობის გამო.

#### ჰიპერპარამეტრების ტესტირება ამ არქიტექტურაზე

ვცადეთ 2 ვარიაცია, იმავე არქიტექტურაზე:

| ვარიაცია | Val accuracy | Val F1 (macro) |
|---|---|---|
| Original (lr=0.001) | 0.5693 | 0.4663 |
| **Lower LR (lr=0.0005)** | **0.5916** | **0.5359** |
| Weight decay (1e-4) | 0.5572 | 0.4711 |

დაბალი learning rate-ით მნიშვნელოვნად გაუმჯობესდა F1-score (განსაკუთრებით მცირე კლასებზე), ხოლო weight decay-ის დამატებამ ნაკლები ეფექტი მოახდინა — სავარაუდოდ იმიტომ, რომ Architecture 2-ს უკვე ჰქონდა საკმარისი რეგულარიზაცია (BatchNorm + Dropout).
### Architecture 3 — Residual CNN (Skip Connections)

3 residual block-ით (skip connection-ებით), იმავე channel progression-ით (32→64→128). Skip connection-ები ეხმარება gradient-ის backward pass-ში ჩავიდეს ღრმად ქსელში vanishing gradient-ის თავიდან არიდების მიზნით.

**შედეგი (15 epoch):**
- Train accuracy: 0.7795, Val accuracy: 0.6188, Val F1 (macro): 0.5863

**ანალიზი:** ეს არქიტექტურა აჩვენებს საუკეთესო შედეგს ყველა მეტრიკში, მაგრამ ასევე ყველაზე მკაფიო overfitting-ს — train accuracy 78%-მდე ადის, val accuracy კი 62%-მდე, და val loss epoch 10-ის შემდეგ კვლავ იწყებს ზრდას, მიუხედავად BatchNorm/Dropout-ის არსებობისა. Skip connection-ების გამო რეგულარიზაცია არ აღკვეთს overfitting-ს ბოლომდე.  მეტი capacity შეიძლება მოგვცეს უკეთესი პერფომანსი, მაგრამ გვაქვს მეტი overfitting-ის რისკი.

## საუკეთესო მოდელის ანალიზი — Confusion Matrix

Architecture 3 (ResCNN)-ის confusion matrix-ის ანალიზმა გამოაჩინა შემდეგი:

- **Disgust კლასი პრაქტიკულად არასოდეს არ პროგნოზირდება** — ეს პირდაპირ კავშირშია მონაცემების დისბალანსთან (მხოლოდ 436 სავარჯიშო სემპლი). მოდელი ამ კლასს თითქმის უგულებელყოფს.
- **Happy** (760/882 სწორი) — ყველაზე მეტი მონაცემი და ყველაზე მკაფივი visual pattern.
- **Fear, Sad და Angry ერთმანეთში ერევა** ხშირად — ეს ცნობილი პრობლემაა FER2013-ში, რადგან ამ ემოციების სახის გამომეტყველება ვიზუალურად მსგავსია.
- **Neutral ხშირად ერევა Sad-ში** — სუბტილური გამომეტყველებები რთულია გასარჩევად.

ეს კონკრეტული მტკიცებულება (raw accuracy-ის ნაცვლად) აჩვენებს, რომ overall accuracy-ის გამოყენებამ მარტო შეიძლება არასწორი წარმოდგენა მოგვცეს — F1-score (macro) და confusion matrix ერთად აუცილებელია ამ ტიპის imbalanced dataset-ის სწორი შეფასებისთვის.

## შემაჯამებელი ცხრილი

| Architecture | Val Accuracy | Val F1 (macro) | Overfitting? |
|---|---|---|---|
| 1. Baseline CNN | 0.4746 | 0.4131 | მსუბუქი, epoch ~8-დან |
| 2. Deeper CNN + BatchNorm + Dropout | 0.5916 (lr=0.0005-ით) | 0.5359 | მინიმალური |
| 3. Residual CNN | 0.6188 | 0.5863 | მნიშვნელოვანი, epoch ~10-დან |

## დასკვნები

1. **Regularization (BatchNorm + Dropout) მნიშვნელოვნად ამცირებს overfitting-ს**, თუმცა capacity-ის შეზღუდვის გამო პერფომანსი არც ისე კარგია.
2. **Skip connection-ები ზრდის capacity-ს და performance-ს**, მაგრამ ზრდის overfitting-ის რისკს — საჩვენებელია, რომ architecture-ის სირთულის ზრდას თან ახლავს ახალი trade-off-ები.
3. **Learning rate-ის სიდიდე მნიშვნელოვანია** — დაბალმა LR (0.0005) უკეთესი შედეგი მოგვცა  Architecture 2-ში, ვიდრე weight decay-ის დამატებამ.
4. **კლასების დისბალანსი** დავალების ერთ-ერთი მთავარი გამოწვევაა — accuracy-ის ნაცვლად F1-score და confusion matrix გვაჩვენებს რეალურ სურათს, განსაკუთრებით Disgust კლასისთვის, რომელსიც მოდელი თითქმის არასდროს არ იცნობს სწორად.


## Wandb Tracking

ყველა ექსპერიმენტი დალოგილია W&B-ში, პროექტი: [`fer2013-emotion-recognition`]https://wandb.ai/tatiak-free-university-of-tbilisi-/fer2013-emotion-recognition 
