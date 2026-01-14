import seaborn as sns
import matplotlib.pyplot as plt

sns.pairplot(df, hue="species")
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

X = df[iris.feature_names]
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

lr = LogisticRegression(max_iter=200)
dt = DecisionTreeClassifier(max_depth=3)

lr.fit(X_train, y_train)
dt.fit(X_train, y_train)

print("LR Accuracy:", accuracy_score(y_test, lr.predict(X_test)))
print("DT Accuracy:", accuracy_score(y_test, dt.predict(X_test)))



from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, lr.predict(X_test))
sns.heatmap(cm, annot=True)
plt.show()

def predict(sl, sw, pl, pw):
    return iris.target_names[lr.predict([[sl, sw, pl, pw]])[0]]

print(predict(5.1, 3.5, 1.4, 0.2))
