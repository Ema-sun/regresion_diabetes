import pandas as pd
import statsmodels.api as sm
from sklearn.datasets import load_diabetes

# a) Carga del Dataset (10 indicadores independientes + 1 variable objetivo)
diabetes = load_diabetes()
X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
y = pd.Series(diabetes.target, name="Progression")

# b) Agregamos la constante requerida por statsmodels (Término de intercepción 'b0')
X_const = sm.add_constant(X)

# c) Creación y ajuste del modelo de Regresión Lineal Múltiple Ordinaria (OLS)
modelo_ols = sm.OLS(y, X_const).fit()

# d) Impresión de los resultados exhaustivos
print(modelo_ols.summary())