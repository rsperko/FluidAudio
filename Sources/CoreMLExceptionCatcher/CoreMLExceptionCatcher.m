#import "CoreMLExceptionCatcher.h"

NSErrorDomain const FACoreMLExceptionErrorDomain = @"FluidAudio.CoreMLException";
NSString *const FACoreMLExceptionNameKey = @"FACoreMLExceptionName";

id<MLFeatureProvider> _Nullable FACatchingPrediction(
    MLModel *model, id<MLFeatureProvider> input, MLPredictionOptions *options, NSError *_Nullable *_Nullable error) {
    @try {
        return [model predictionFromFeatures:input options:options error:error];
    } @catch (NSException *exception) {
        if (error) {
            *error = [NSError errorWithDomain:FACoreMLExceptionErrorDomain
                                         code:1
                                     userInfo:@{
                                         FACoreMLExceptionNameKey : exception.name,
                                         NSLocalizedDescriptionKey : exception.reason ?: exception.name,
                                     }];
        }
        return nil;
    }
}
