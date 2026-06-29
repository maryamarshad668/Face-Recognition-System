#task 1

import os
import numpy as np
from PIL import Image
import random

def load_img(path):
    img = Image.open(path).convert("L")
    img = img.resize((100, 100))
    return np.array(img).flatten()

def standardize(X):
    m = np.mean(X, axis=0)
    s = np.std(X, axis=0) + 1e-8
    return (X - m)/s, m, s

def pca(X):
    print("   PCA started")
    cov = np.cov(X, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    idx = np.argsort(vals)[::-1]
    vals = vals[idx]
    vecs = vecs[:, idx]

    total = np.sum(vals)
    running = 0
    k = 0
    for v in vals:
        running += v
        k += 1
        if running / total >= 0.99:
            break

    print("   PCA finished with", k, "components")
    return vecs[:, :k]

def recon_err(x, m, s, basis):
    x_std = (x - m)/s
    p = x_std @ basis
    r = p @ basis.T
    return np.linalg.norm(x_std - r)

def identify(folder):
    print("Reading folder...")
    files = os.listdir(folder)
    print("Total files found:", len(files))

    persons = {}

    for f in files:
        if "_" not in f:
            continue
        person = f.split("_")[0]
        persons.setdefault(person, []).append(f)

    print("Total persons found:", len(persons))

    models = {}
    tests = []

    for person, imgs in persons.items():
        print("\nTraining person:", person)

        if len(imgs) < 2:
            print("   Not enough images, skipped")
            continue

        random.shuffle(imgs)
        train = imgs[:-1]
        test = imgs[-1]

        print("   Training images:", len(train))

        X = [load_img(os.path.join(folder, t)) for t in train]
        X = np.array(X)

        Xs, m, s = standardize(X)
        basis = pca(Xs)

        models[person] = (m, s, basis)
        tests.append((person, load_img(os.path.join(folder, test))))

    print("\nTesting started")
    correct = 0

    for true, img in tests:
        errors = {}
        for p, (m, s, b) in models.items():
            errors[p] = recon_err(img, m, s, b)

        pred = min(errors, key=errors.get)
        print("Actual:", true, "| Predicted:", pred)

        if pred == true:
            correct += 1

    print("\nAccuracy:", correct / len(tests))

identify(r"C:\Users\User\Desktop\AI\yalefaces\yale")




#task2

# import os
# import numpy as np
# from PIL import Image
# import random

# def load_img(path):
#     img = Image.open(path).convert("L")
#     img = img.resize((100, 100))
#     return np.array(img).flatten()

# def standardize(X):
#     m = np.mean(X, axis=0)
#     s = np.std(X, axis=0) + 1e-8
#     return (X - m)/s, m, s

# def pca(X):
#     cov = np.cov(X, rowvar=False)
#     vals, vecs = np.linalg.eigh(cov)
#     idx = np.argsort(vals)[::-1]
#     vecs = vecs[:, idx]
#     total = np.sum(vals)
#     running = 0
#     k = 0
#     for v in vals:
#         running += v
#         k += 1
#         if running/total >= 0.99:
#             break
#     return vecs[:, :k]

# def recon_err(x, m, s, basis):
#     x_std = (x - m)/s
#     p = x_std @ basis
#     r = p @ basis.T
#     return np.linalg.norm(x_std - r)

# def facial_expr(folder):
#     expressions = ["happy","normal","sad","sleepy","surprised","wink"]
#     subjects = {}
#     for f in os.listdir(folder):
#         if "_" not in f:
#             continue
#         sub = f.split("_")[0]
#         expr = f.split("_")[1].split(".")[0].lower()
#         if expr not in expressions:
#             continue
#         subjects.setdefault(sub, []).append((f, expr))
#     all_subs = list(subjects.keys())
#     random.shuffle(all_subs)
#     train = all_subs[:10]
#     test = all_subs[10:]
#     print("Training subjects:", train)
#     print("Testing subjects:", test)
#     models = {}
#     for expr in expressions:
#         X = []
#         for s in train:
#             for f, e in subjects[s]:
#                 if e == expr:
#                     X.append(load_img(os.path.join(folder, f)))
#         if len(X) == 0:
#             continue
#         X = np.array(X)
#         Xs, m, s_ = standardize(X)
#         models[expr] = (m, s_, pca(Xs))
#     print("Expression PCA models trained:", list(models.keys()))
#     correct = 0
#     total = 0
#     for s in test:
#         for f, e_true in subjects[s]:
#             img = load_img(os.path.join(folder, f))
#             errors = {ex: recon_err(img, m, s_, b) for ex, (m, s_, b) in models.items()}
#             pred = min(errors, key=errors.get)
#             print("Actual:", e_true, "| Predicted:", pred)
#             if pred == e_true:
#                 correct += 1
#             total += 1
#     print("\nFacial Expression Recognition Accuracy:", correct/total)

# facial_expr(r"C:\Users\User\Desktop\AI\yalefaces\yale")
