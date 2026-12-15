#ifndef CoreMLExceptionCatcher_h
#define CoreMLExceptionCatcher_h

#import <CoreML/CoreML.h>

NS_ASSUME_NONNULL_BEGIN

extern NSErrorDomain const FACoreMLExceptionErrorDomain;
extern NSString *const FACoreMLExceptionNameKey;

id<MLFeatureProvider> _Nullable FACatchingPrediction(
    MLModel *model, id<MLFeatureProvider> input, MLPredictionOptions *options, NSError *_Nullable *_Nullable error);

NS_ASSUME_NONNULL_END

#endif
