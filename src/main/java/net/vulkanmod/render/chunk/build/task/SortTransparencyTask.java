package net.vulkanmod.render.chunk.build.task;

import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.chunk.build.UploadBuffer;
import net.vulkanmod.render.chunk.build.thread.BuilderResources;
import net.vulkanmod.render.chunk.build.thread.ThreadBuilderPack;
import net.vulkanmod.render.vertex.QuadSorter;
import net.vulkanmod.render.vertex.TerrainBuilder;
import net.vulkanmod.render.vertex.TerrainRenderType;
import org.joml.Vector3d;

public class SortTransparencyTask extends ChunkTask {
    private final int originX;
    private final int originY;
    private final int originZ;
    private final int originGeneration;

    public SortTransparencyTask(RenderSection renderSection, Vector3d cameraPos) {
        super(renderSection, cameraPos);
        this.originX = renderSection.xOffset();
        this.originY = renderSection.yOffset();
        this.originZ = renderSection.zOffset();
        this.originGeneration = renderSection.getOriginGeneration();
    }

    public String name() {
        return "rend_chk_sort";
    }

    public Result runTask(BuilderResources context) {
        ThreadBuilderPack builderPack = context.builderPack;

        if (this.cancelled.get() || this.section.getOriginGeneration() != this.originGeneration) {
            return Result.CANCELLED;
        }

        Vector3d cameraPos = WorldRenderer.getCameraPos();
        float x = (float) cameraPos.x;
        float y = (float) cameraPos.y;
        float z = (float) cameraPos.z;

        CompiledSection compiledSection = this.section.getCompiledSection();
        QuadSorter.SortState transparencyState = compiledSection.transparencyState;

        if (transparencyState == null || this.section.getOriginGeneration() != this.originGeneration) {
            return Result.CANCELLED;
        }

        TerrainBuilder bufferBuilder = builderPack.builder(TerrainRenderType.TRANSLUCENT);
        bufferBuilder.begin();
        bufferBuilder.restoreSortState(transparencyState);

        bufferBuilder.setupQuadSorting(x - (float) this.originX, y - (float) this.originY, z - (float) this.originZ);
        TerrainBuilder.DrawState drawState = bufferBuilder.endDrawing();

        CompileResult compileResult = new CompileResult(this.section, false, this.originX, this.originY, this.originZ, this.originGeneration);
        UploadBuffer uploadBuffer = new UploadBuffer(bufferBuilder, drawState);
        compileResult.renderedLayers.put(TerrainRenderType.TRANSLUCENT, uploadBuffer);

        bufferBuilder.reset();

        if (this.cancelled.get() || this.section.getOriginGeneration() != this.originGeneration) {
            compileResult.free();
            return Result.CANCELLED;
        }

        taskDispatcher.scheduleSectionUpdate(compileResult);
        return Result.SUCCESSFUL;
    }
}
