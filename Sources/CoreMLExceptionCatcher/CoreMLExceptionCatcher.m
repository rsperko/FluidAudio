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
                                         FACoreMLExceptionNameKey : exception.name ?: @"NSException",
                                         NSLocalizedDescriptionKey : exception.reason ?: exception.name ?: @"NSException",
                                     }];
        }
        return nil;
    } @catch (id thrown) {
        if (error) {
            *error = [NSError errorWithDomain:FACoreMLExceptionErrorDomain
                                         code:1
                                     userInfo:@{
                                         FACoreMLExceptionNameKey : NSStringFromClass([thrown class]) ?: @"id",
                                         NSLocalizedDescriptionKey : [thrown description] ?: @"Core ML threw an object",
                                     }];
        }
        return nil;
    }
}
