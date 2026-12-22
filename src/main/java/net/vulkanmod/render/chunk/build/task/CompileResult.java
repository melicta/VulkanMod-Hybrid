package net.vulkanmod.render.chunk.build.task;

import net.minecraft.client.renderer.chunk.VisibilitySet;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.vulkanmod.interfaces.VisibilitySetExtended;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.build.UploadBuffer;
import net.vulkanmod.render.vertex.QuadSorter;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.hybrid.VoxelSectionData;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;

public class CompileResult {
    public final RenderSection renderSection;
    public final boolean fullUpdate;
    public final int originX;
    public final int originY;
    public final int originZ;
    public final int originGeneration;

    final List<BlockEntity> globalBlockEntities = new ArrayList<>();
    final List<BlockEntity> blockEntities = new ArrayList<>();
    public final EnumMap<TerrainRenderType, UploadBuffer> renderedLayers = new EnumMap<>(TerrainRenderType.class);

    VisibilitySet visibilitySet;
    QuadSorter.SortState transparencyState;
    CompiledSection compiledSection;
    VoxelSectionData voxelSectionData;

    CompileResult(RenderSection renderSection, boolean fullUpdate) {
        this(renderSection, fullUpdate,
                renderSection.xOffset(), renderSection.yOffset(), renderSection.zOffset(),
                renderSection.getOriginGeneration());
    }

    CompileResult(RenderSection renderSection, boolean fullUpdate,
                  int originX, int originY, int originZ, int originGeneration) {
        this.renderSection = renderSection;
        this.fullUpdate = fullUpdate;
        this.originX = originX;
        this.originY = originY;
        this.originZ = originZ;
        this.originGeneration = originGeneration;
    }

    public boolean matchesOrigin(RenderSection section) {
        return section != null
                && section.getOriginGeneration() == this.originGeneration
                && section.xOffset == this.originX
                && section.yOffset == this.originY
                && section.zOffset == this.originZ;
    }

    public void free() {
        for (UploadBuffer uploadBuffer : this.renderedLayers.values()) {
            if (uploadBuffer != null) {
                uploadBuffer.release();
            }
        }
        this.renderedLayers.clear();
        this.voxelSectionData = null;
        this.transparencyState = null;
        this.blockEntities.clear();
        this.globalBlockEntities.clear();
    }

    public void updateSection() {
        this.renderSection.updateGlobalBlockEntities(globalBlockEntities);
        this.renderSection.setCompiledSection(compiledSection);
        this.renderSection.setVisibility(((VisibilitySetExtended)visibilitySet).getVisibility());
        this.renderSection.setCompletelyEmpty(compiledSection.isCompletelyEmpty);
        this.renderSection.setContainsBlockEntities(!blockEntities.isEmpty());
        VoxelSectionData prev = this.renderSection.getVoxelSectionData();
        this.renderSection.setVoxelSectionData(voxelSectionData);
        if (prev != voxelSectionData) {
            VoxelSectionData.notifySectionChanged();
        }
    }
}
