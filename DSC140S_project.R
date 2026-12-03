library(readr)
spotify = read_csv("/Users/rayer/Downloads/spotify_data_set.csv")

spotify = na.omit(spotify)

View(spotify)

spot_num = spotify[, sapply(spotify, is.numeric)]

cor(spot_num)

library(ggplot2)
library(caret)

inTrain = createDataPartition(y=spotify$release_year, p=0.8, list=FALSE)

train = spotify[inTrain, ]
test = spotify[-inTrain, ]

xtrain = train[,c("track_number", "track_popularity", "artist_popularity", "artist_followers", "album_total_tracks", "track_duration_min", "release_year")]
ytrain = train$release_year

xtest = test[,c("track_number", "track_popularity", "artist_popularity", "artist_followers", "album_total_tracks", "track_duration_min", "release_year")]
ytest = test$release_year

library(class)

for (x in 1:10) {
  dropout_pred = knn(train = xtrain, test = xtest, cl = ytrain, k=x)
  confusion_matrix = table(Predicted = dropout_pred, Actual = ytest)
  accuracy = sum(diag(confusion_matrix)) / sum(confusion_matrix)
  cat("Accuracy:", x, accuracy*100, "%\n")
  
}

dropout_pred = knn(train = xtrain, test = xtest, cl = ytrain, k=8)
confusion_matrix = table(Predicted = dropout_pred, Actual = ytest)
accuracy = sum(diag(confusion_matrix)) / sum(confusion_matrix)
cat("Accuracy:", accuracy*100, "%\n")
print(confusion_matrix)

inTrain = createDataPartition(y=spotify$release_year, p=0.8, list=FALSE)

train = spotify[inTrain, ]
test = spotify[-inTrain, ]

xtrain = train[,c("track_number", "track_popularity", "artist_popularity", "artist_followers", "album_total_tracks", "track_duration_min")]
ytrain = train$release_year

xtest = test[,c("track_number", "track_popularity", "artist_popularity", "artist_followers", "album_total_tracks", "track_duration_min")]
ytest = test$release_year

library(class)

for (x in 1:10) {
  dropout_pred = knn(train = xtrain, test = xtest, cl = ytrain, k=x)
  confusion_matrix = table(Predicted = dropout_pred, Actual = ytest)
  accuracy = sum(diag(confusion_matrix)) / sum(confusion_matrix)
  cat("Accuracy:", x, accuracy*100, "%\n")
  
}

dropout_pred = knn(train = xtrain, test = xtest, cl = ytrain, k=8)
confusion_matrix = table(Predicted = dropout_pred, Actual = ytest)
accuracy = sum(diag(confusion_matrix)) / sum(confusion_matrix)
cat("Accuracy:", accuracy*100, "%\n")
print(confusion_matrix)

xtrain = train[,c("album_total_tracks", "track_duration_min")]
ytrain = train$release_year

xtest = test[,c("album_total_tracks", "track_duration_min")]
ytest = test$release_year

for (x in 1:10) {
  dropout_pred = knn(train = xtrain, test = xtest, cl = ytrain, k=x)
  confusion_matrix = table(Predicted = dropout_pred, Actual = ytest)
  accuracy = sum(diag(confusion_matrix)) / sum(confusion_matrix)
  cat("Accuracy:", x, accuracy*100, "%\n")
  
}

dropout_pred = knn(train = xtrain, test = xtest, cl = ytrain, k=8)
confusion_matrix = table(Predicted = dropout_pred, Actual = ytest)
accuracy = sum(diag(confusion_matrix)) / sum(confusion_matrix)
cat("Accuracy:", accuracy*100, "%\n")
print(confusion_matrix)

# I figured this model would be inaccurate based on the target, but this is 
# hilariously bad. First I tried using every numerical column as a feature, and 
# then I tried just the one's that had the highest correlation score. I guess 
# before hand that total_album_tracks and track_duration_min would have the 
# highest correlation because they seemed the most time period dependent, and I
# was right. I also tried different values for the number of neighbors and found 
# 8 to be the most accurate for both.
# ---------------------------------------------------

library(neuralnet)

# Question 3 
# Does track popularity increase artist popularity?

cor(spot_num)
ggplot(spotify) + geom_point(aes(x=track_popularity, y=artist_popularity))

linear_model = lm(spotify$track_popularity~spotify$artist_popularity)

coefs = coef(linear_model)
lm_slope = coefs[2]
lm_intercept = coefs[1]
print(lm_slope)
print(lm_intercept)

ggplot(spotify) + geom_point(aes(x=track_popularity, y=artist_popularity)) +
  geom_smooth(aes(x=track_popularity, y=artist_popularity), se=F, method="lm")

spotify_scaled = scale(spot_num)

spotify_scaled = as.data.frame(spotify_scaled)

train_index = createDataPartition(spotify_scaled$artist_popularity, p = 0.8, list=FALSE)

train_data = spotify_scaled[train_index, ]
test_data = spotify_scaled[-train_index, ]

formula = artist_popularity ~ track_popularity

nn = neuralnet(formula, 
               data = train_data, 
               hidden = 2, 
               linear.output = TRUE)

predictions = compute(nn, test_data["track_popularity"])

actual = test_data$artist_popularity
pred = predictions$net.result
cor(pred, actual)
mean((actual - pred)^2)^(1/2)

plot_data = data.frame(actual=actual, pred=pred, x=test_data$track_popularity)

ggplot(plot_data) +
  geom_point(aes(x=x, y=actual, color="Actual"), 
             shape="triangle", size=3) +
  geom_point(aes(x=x, y=pred, color="Predicted"), 
             shape="square", size=3) +
  labs(x="Track Popularity", y="Artist Popularity") +
  scale_color_manual(
    name="", 
    values = c("Actual" = "darkblue", 
               "Predicted" = "darkred")
  )







