#pragma once
#include "Kismet/BlueprintFunctionLibrary.h"
#include "StrandLab.generated.h"

class UGroomAsset;
class UGroomBindingAsset;
class USkeletalMesh;

UCLASS()
class UStrandLabLibrary : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    UFUNCTION(BlueprintCallable, Category="Workbench|Strands")
    static FString DumpGroom(UGroomAsset* Groom, const FString& Directory);

    UFUNCTION(BlueprintCallable, Category="Workbench|Strands")
    static FString SetTargetPositions(USkeletalMesh* Target, const FString& Filename);
    UFUNCTION(BlueprintCallable, Category="Workbench|Strands")
    static FString DumpTarget(USkeletalMesh* Target,const FString& Filename);

    UFUNCTION(BlueprintCallable, Category="Workbench|Strands")
    static FString BindAndBake(UGroomBindingAsset* Preset, USkeletalMesh* Target, const FString& PackagePath, const FString& Directory, bool bExportCards = false);
};
