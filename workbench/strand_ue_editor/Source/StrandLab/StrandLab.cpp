#include "StrandLab.h"
#include "GroomAsset.h"
#include "MeshDescription.h"
#include "StaticMeshAttributes.h"
#include "GroomBindingAsset.h"
#include "GroomBlueprintLibrary.h"
#include "GroomRBFDeformer.h"
#include "AssetCompilingManager.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/StaticMesh.h"
#include "HAL/FileManager.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"

IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, StrandLab, "StrandLab");

namespace
{
template<class T>
void WriteArray(FArchive& Archive, const TArray<T>& Array)
{
    int32 Count = Array.Num();
    Archive << Count;
    if (Count)
    {
        Archive.Serialize(const_cast<T*>(Array.GetData()), int64(Count) * sizeof(T));
    }
}
}

FString UStrandLabLibrary::DumpGroom(UGroomAsset* Groom, const FString& Directory)
{
    if (!Groom || !IFileManager::Get().MakeDirectory(*Directory, true))
        return TEXT("Missing groom or output directory");
    const FHairDescriptionGroups& Groups = Groom->GetHairDescriptionGroups();
    if (!Groups.HairGroups.Num()) return TEXT("Empty source groom");
    for (int32 Index = 0; Index < Groups.HairGroups.Num(); ++Index)
    {
        const FHairDescriptionGroup& Group = Groups.HairGroups[Index];
        for (int32 IsGuide = 0; IsGuide <= 1; ++IsGuide)
        {
            const FHairStrandsRawDatas& Input = IsGuide ? Group.Guides : Group.Strands;
            if (!Input.GetNumCurves()) continue;
            const FString Name = FString::Printf(TEXT("group_%02d_%s.bin"), Index,
                IsGuide ? TEXT("guides") : TEXT("strands"));
            TUniquePtr<FArchive> File(IFileManager::Get().CreateFileWriter(*(Directory / Name)));
            if (!File) return TEXT("Cannot create strand file");
            uint32 Magic = 0x31525547;
            *File << Magic;
            WriteArray(*File, Input.StrandsCurves.CurvesCount);
            WriteArray(*File, Input.StrandsPoints.PointsPosition);
            WriteArray(*File, Input.StrandsPoints.PointsRadius);
            WriteArray(*File, Input.StrandsCurves.CurvesRootUV);
            WriteArray(*File, Input.StrandsCurves.ClumpIDs);
            if (!File->Close()) return TEXT("Strand write failed");
        }
    }
    return FString();
}

namespace {
FString WriteCard(const UStaticMesh* Mesh, const FString& File)
{
    const FMeshDescription* Data = Mesh->GetMeshDescription(0);
    if (!Data) return TEXT("Missing authoring mesh description on a hair card");
    const FStaticMeshConstAttributes Attr(*Data);
    auto UV = Attr.GetVertexInstanceUVs();
    if (UV.GetNumChannels() < 1) return TEXT("The card has no texture coordinates");
    TArray<FVector3f> Positions, Normals, Tangents;
    TArray<float> Signs;
    TArray<FVector2f> Coordinates;
    TArray<int32> Indices;
    TMap<FVertexInstanceID,int32> Rows;
    for (const FTriangleID Tri : Data->Triangles().GetElementIDs())
    {
        for (const FVertexInstanceID V : Data->GetTriangleVertexInstances(Tri))
        {
            int32* Row = Rows.Find(V);
            if (!Row)
            {
                const int32 NewRow = Positions.Add(Attr.GetVertexPositions()[Data->GetVertexInstanceVertex(V)]);
                Normals.Add(Attr.GetVertexInstanceNormals()[V]);
                Tangents.Add(Attr.GetVertexInstanceTangents()[V]);
                Signs.Add(Attr.GetVertexInstanceBinormalSigns()[V]);
                Coordinates.Add(UV.Get(V,0));
                Row = &Rows.Add(V,NewRow);
            }
            Indices.Add(*Row);
        }
    }
    TUniquePtr<FArchive> Out(IFileManager::Get().CreateFileWriter(*File));
    if (!Out) return TEXT("Could not open card output");
    uint32 Tag=0x31445243; *Out << Tag;
    WriteArray(*Out,Positions); WriteArray(*Out,Normals); WriteArray(*Out,Tangents);
    WriteArray(*Out,Signs); WriteArray(*Out,Coordinates); WriteArray(*Out,Indices);
    return Out->Close() ? FString() : FString(TEXT("Could not finish card output"));
}
}

FString UStrandLabLibrary::BindAndBake(UGroomBindingAsset* Preset, USkeletalMesh* Target,
    const FString& PackagePath, const FString& Directory, bool bExportCards)
{
    if (!Preset || !Target || !Preset->GetGroom()) return TEXT("Missing source groom binding or target");
    USkeletalMesh* Source = Preset->GetSourceSkeletalMesh();
    if (!Source) Source = Preset->GetTargetSkeletalMesh();
    if (!Source) return TEXT("Preset has no rest skeletal mesh");
    UGroomAsset* Input = DuplicateObject<UGroomAsset>(Preset->GetGroom(), GetTransientPackage());
    Input->GetHairGroupsCards().Reset();
    Input->GetHairGroupsMeshes().Reset();
    bool bDecimated = false;
    for (FHairGroupsInterpolation& Entry : Input->GetHairGroupsInterpolation())
    {
        auto& Settings = Entry.DecimationSettings;
        bDecimated |= Settings.CurveDecimation != 1 || Settings.VertexDecimation != 1;
        Settings.CurveDecimation = Settings.VertexDecimation = 1;
    }
    if (bDecimated)
    {
        FPropertyChangedEvent Event(FHairDecimationSettings::StaticStruct()->FindPropertyByName(
            GET_MEMBER_NAME_CHECKED(FHairDecimationSettings, CurveDecimation)));
        Input->PostEditChangeProperty(Event);
    }
    FAssetCompilingManager::Get().FinishAllCompilation();
    // Preserve the engine-library groom on the saved binding. The transient undecimated
    // copy is only used by the native RBF bake, which requires full source vertex counts.
    UGroomBindingAsset* Binding = UGroomBlueprintLibrary::CreateNewGroomBindingAssetWithPath(
        PackagePath, Preset->GetGroom(), Target, 100, Source, Preset->GetMatchingSection());
    FAssetCompilingManager::Get().FinishAllCompilation();
    if (!Binding || !Binding->IsValid()) return TEXT("Native binding failed");
    UGroomBindingAsset* BakeBinding = DuplicateObject<UGroomBindingAsset>(Binding, GetTransientPackage());
    BakeBinding->SetGroom(Input);
    UGroomAsset* Result = DuplicateObject<UGroomAsset>(Input, GetTransientPackage());
    if (bExportCards)
    {
        for (const auto& Src : Preset->GetGroom()->GetHairGroupsCards())
        {
            if (!Src.ImportedMesh || Src.GroupIndex < 0 || Src.LODIndex < 0) continue;
            auto NewCard = Src;
            NewCard.ImportedMesh = DuplicateObject<UStaticMesh>(Src.ImportedMesh, GetTransientPackage(),
                MakeUniqueObjectName(GetTransientPackage(), UStaticMesh::StaticClass(), Src.ImportedMesh->GetFName()));
            if (!NewCard.ImportedMesh) return TEXT("Could not duplicate the source card");
            Result->GetHairGroupsCards().Add(NewCard);
        }
        if (Result->GetHairGroupsCards().IsEmpty()) return TEXT("The source groom has no card meshes");
    }
    FGroomRBFDeformer().GetRBFDeformedGroomAsset(Input, BakeBinding, nullptr, 0, Result, nullptr, false);
    FAssetCompilingManager::Get().FinishAllCompilation();
    FString Error = DumpGroom(Result, Directory);
    if (!Error.IsEmpty()) return Error;
    for (const auto& Card : Result->GetHairGroupsCards())
    {
        Error = WriteCard(Card.ImportedMesh, Directory / FString::Printf(TEXT("card-g%d-lod%d.bin"),Card.GroupIndex,Card.LODIndex));
        if (!Error.IsEmpty()) return Error;
    }
    return FString();
}

FString UStrandLabLibrary::SetTargetPositions(USkeletalMesh* Target, const FString& Filename)
{
    if (!Target || !Target->GetPathName().StartsWith(TEXT("/Game/"))) return TEXT("Expected a private duplicate skeletal mesh");
    FMeshDescription* Mesh = Target->GetMeshDescription(0);
    if (!Mesh) return TEXT("Missing editable LOD0 description");
    TUniquePtr<FArchive> File(IFileManager::Get().CreateFileReader(*Filename));
    if (!File || File->TotalSize()!=int64(Mesh->Vertices().Num())*sizeof(FVector3f))
        return TEXT("Target and signed LOD0 topology counts differ");
    FStaticMeshAttributes Attr(*Mesh);
    auto Position = Attr.GetVertexPositions();
    TArray<FVector3f> Values;
    Values.SetNumUninitialized(Mesh->Vertices().Num());
    File->Serialize(Values.GetData(), File->TotalSize());
    int32 Index=0;
    for (FVertexID ID : Mesh->Vertices().GetElementIDs())
    {
        if (Values[Index].ContainsNaN() || (Values[Index] - Position[ID]).Size() > 7.f)
            return FString::Printf(TEXT("Unexpected topology/mount at vertex %d"), Index);
        ++Index;
    }
    Index=0;
    for (FVertexID ID : Mesh->Vertices().GetElementIDs()) Position[ID]=Values[Index++];
    Target->CommitMeshDescription(0);
    Target->Build();
    FAssetCompilingManager::Get().FinishAllCompilation();
    Target->MarkPackageDirty();
    return FString();
}

FString UStrandLabLibrary::DumpTarget(USkeletalMesh* Target, const FString& Filename)
{
    if (!Target) return TEXT("Missing skeletal mesh");
    const FMeshDescription* Mesh = Target->GetMeshDescription(0);
    if (!Mesh) return TEXT("LOD0 source geometry unavailable");
    TUniquePtr<FArchive> File(IFileManager::Get().CreateFileWriter(*Filename));
    if (!File) return TEXT("Unable to create mesh registration file");
    FStaticMeshConstAttributes Attr(*Mesh);
    auto Position = Attr.GetVertexPositions();
    TArray<FVector3f> Points;
    for (FVertexID ID : Mesh->Vertices().GetElementIDs()) Points.Add(Position[ID]);
    WriteArray(*File, Points);
    if (!File->Close()) return TEXT("Target write failed");
    TArray<int32> Indices;
    TArray<FVector2f> UVs;
    const auto Texcoords = Attr.GetVertexInstanceUVs();
    for (FTriangleID Triangle : Mesh->Triangles().GetElementIDs())
    {
        for (FVertexInstanceID Corner : Mesh->GetTriangleVertexInstances(Triangle))
        {
            Indices.Add(Mesh->GetVertexInstanceVertex(Corner).GetValue());
            UVs.Add(Texcoords.Get(Corner, 0));
        }
    }
    TUniquePtr<FArchive> Topology(IFileManager::Get().CreateFileWriter(*(Filename + TEXT(".topology"))));
    if (!Topology) return TEXT("Unable to create corner stream");
    WriteArray(*Topology, Indices);
    WriteArray(*Topology, UVs);
    return Topology->Close() ? FString() : FString(TEXT("Corner stream write failed"));
}
