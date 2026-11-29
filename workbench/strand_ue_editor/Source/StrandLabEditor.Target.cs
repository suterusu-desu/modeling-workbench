using UnrealBuildTool;

public class StrandLabEditorTarget : TargetRules
{
    public StrandLabEditorTarget(TargetInfo target) : base(target)
    {
        Type = TargetType.Editor;
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
        ExtraModuleNames.Add("StrandLab");
    }
}
