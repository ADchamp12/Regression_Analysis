rm(list = ls())

#running all the libraries
library(stats)
library(olsrr)
library(dplyr)
library(lattice)
library(caret)
library(glmnet)
library(MASS)
library(car)
library(knitr)
setwd("C:/Users/Ril/Desktop/Datas/Swagata")
data_dr <- read.csv("C:/Users/Ril/Desktop/Datas/Swagata/regression_project/population_drinking1.csv", header = TRUE, sep =',')
data_dr <- data_dr[,-(1:2)]

colnames(data_dr) <- c("Urb_pop", "lb", "wcomp", "lcomp", "cdr")
attach(data_dr)

library(ggplot2)
head(data_dr)

#fitting full model
m <- lm(cdr ~ Urb_pop + lb + wcomp + lcomp, data = data_dr)
summary(m)



#observed vd fitted in full model
df4 <- data.frame(cdr, m$fitted.values)
ggplot(data = df4) + geom_point(mapping = aes(cdr, m$fitted.values), col = "blue") + geom_abline(slope = 1, intercept = 0) + labs(x = "Observed Values", y = "Fitted Values")

#q-q plot
plot(m, 2)

#test for normality
shapiro.test(data_dr$cdr)


#normality assumption is violated, so need to do box-cox transformation

#box-cox
box.cox <- boxcox(m, lambda = seq(-2, 2, 0.001))
best.lam <- box.cox$x[box.cox$y == max(box.cox$y)]

cdr.bc <- (cdr ^ best.lam - 1) / best.lam

data_dr <- cbind(data_dr, cdr.bc)


m.new <- lm(cdr.bc ~ Urb_pop + lb + wcomp + lcomp, data = data_dr)
plot(m.new)
#test for normality of the transformed variable
shapiro.test(cdr.bc)
#acf-pcf
par(mfrow=c(1,2))
acf<-acf(m.new$residuals,main="ACF Plot")
pacf<-pacf(m.new$residuals,main="PACF Plot")

#autocorr test
durbinWatsonTest(m.new)

#test for heteroscedasticity
ncvTest(m.new)

#multicollinearity test
vif(m.new)

#influential points
summary(influence.measures(m.new))


#stepwise regression
summary(step(m.new,direction = "forward"))
summary(step(m.new,direction = "backward"))
summary(step(m.new,direction = "both"))
m.red <- lm(cdr.bc ~ lb + wcomp, data = data_dr)
ols_step_backward_p(m.new)
ols_step_forward_p(m.new)
#comapring
dfols<-ols_step_all_possible(m.new)
df.select <- data.frame(dfols$predictors,dfols$adjr,dfols$aic,dfols$sbic)

#aic for full model vs reduced
ols_aic(m.new, method = "R")
ols_aic(m.red, method = "R")

#cp for full model vs reduced
ols_mallows_cp(m.new, m.new)

#reduced model
m.red <- lm(cdr.bc ~ lb + wcomp, data = data_dr)
#partialresi plot
crPlots(m.red, main="Partial Residual Plot")
#observed vs fitted
library(ggplot2)
data_dr <- cbind(data_dr, m.red$fitted)
ggplot(data = data_dr) + geom_line(mapping = aes(cdr.bc, cdr.bc)) + 
  geom_point(mapping = aes(cdr.bc, m.red$fitted), col = "blue") + 
  labs(y = "Fitted Values", x = "Observed Values")

#residual vs fitted

ggplot(data = data_dr) + 
  geom_point(mapping = aes(y = cdr.bc - m.red$fitted, x = m.red$fitted), col = "blue") + 
  labs(y = "Residual", x = "Fitted Values")

plot(m.red, 1)

#considering the quadratic terms
m.quad <- lm(cdr.bc ~ lb + wcomp + I(lb ^ 2) + I(wcomp ^ 2), data = data_dr)
summary(m.quad)

ols_aic(m.quad)

plot(m.quad, 1)


#considering interaction term
m.int <- lm(cdr.bc ~ lb * wcomp, data = data_dr)
summary(m.int)

ols_aic(m.int)

m.old <- lm(cdr.bc ~ lb * wcomp + lcomp + Urb_pop, data = data_dr)
m.old
ols_mallows_cp(m.red, m.old)
ols_mallows_cp(m.int, m.old)

ols_sbic(m.red, m.old)
ols_sbic(m.int, m.old)


#cross validation
train.control <- trainControl(method = "LOOCV")
model1 <- train(cdr.bc ~ lb + wcomp, data = data_dr, method = "lm",
               trControl = train.control)
model1

model2 <- train(cdr.bc ~ lb * wcomp, data = data_dr, method = "lm",
                trControl = train.control)
model2
#suspicious points
summary(influence.measures(m.red))
ols_plot_resid_lev(m.red)
#removing suspicious points
m.red1 <- lm(cdr.bc ~ lb + wcomp, data = data_dr[-c(20, 38),])
summary(m.red1)

plot(cdr.bc[-c(20, 38)], m.red$fitted.values[-c(20, 38)])
points(cdr.bc[-c(20, 38)], m.red1$fitted.values, col = "red")
abline(a=0, b=1)
ols_aic(m.red1)

train.control <- trainControl(method = "LOOCV")
model3 <- train(cdr.bc ~ lb + wcomp, data = data_dr[-c(20, 38),], method = "lm",
                trControl = train.control)
model3

m.old1 <- lm(cdr.bc ~ lb * wcomp + lcomp + Urb_pop, data = data_dr[-c(20, 38),])

ols_mallows_cp(m.red1, m.old1)

ols_sbic(m.red1, m.old1)

#fitted vs fitted with and without deleting the obs
df.com <- data.frame(m.red$fitted.values[-c(20, 38)], m.red1$fitted.values)
ggplot(data = df.com) + 
  geom_point(mapping = aes(x = m.red$fitted.values[-c(20, 38)], y = m.red1$fitted.values), col = "blue") + 
  geom_abline(slope = 1, intercept = 0, lty = 2) +
  labs(x = "Fitted Values without deleting points", y = "Fitted Values after deleting points")

#lasso

set.seed(seed = 1)
library(glmnet)
cv_model <- cv.glmnet(cbind(Urb_pop, lb, wcomp, lcomp), cdr.bc, family = "gaussian", alpha = 1, simulate = F)
best_lambda <- cv_model$lambda.min

mod.lasso <- glmnet(cbind(Urb_pop, lb, wcomp, lcomp), cdr.bc, family = "gaussian", alpha = 1, lambda = best_lambda) 

beta_hat <- coef(mod.lasso)[,1]


fitted_lasso <- cbind(Urb_pop, lb, wcomp, lcomp) %*% beta_hat[-1] + rep(beta_hat[1], 46)

df2 <- data.frame(fitted_lasso, m.red$fitted.values)
ggplot(data = df2) + 
  geom_point(mapping = aes(x = m.red$fitted.values, y = fitted_lasso), col = "blue") + 
  geom_abline(slope = 1, intercept = 0, lty = 2) +
  labs(x = "Fitted Values from previous model", y = "Fitted Values from LASSO regression")

summary(m.red)
vif(m.red)

shapiro.test(data_dr$cdr.bc)
qqPlot(m.red)
durbinWatsonTest(m.red,simulate = FALSE)
