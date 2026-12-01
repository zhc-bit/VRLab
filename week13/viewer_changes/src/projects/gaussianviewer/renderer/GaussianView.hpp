/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact sibr@inria.fr and/or George.Drettakis@inria.fr
 */
#pragma once

# include "Config.hpp"
# include <core/renderer/RenderMaskHolder.hpp>
# include <core/scene/BasicIBRScene.hpp>
# include <core/system/SimpleTimer.hpp>
# include <core/system/Config.hpp>
# include <core/graphics/Mesh.hpp>
# include <core/view/ViewBase.hpp>
# include <core/renderer/CopyRenderer.hpp>
# include <core/renderer/PointBasedRenderer.hpp>
# include <memory>
#include <chrono>
#include <cstdint>
# include <core/graphics/Texture.hpp>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <functional>
# include "GaussianSurfaceRenderer.hpp"

namespace CudaRasterizer
{
	class Rasterizer;
}

namespace sibr { 

	class BufferCopyRenderer;
	class BufferCopyRenderer2;

	/**
	 * \class RemotePointView
	 * \brief Wrap a ULR renderer with additional parameters and information.
	 */
	class SIBR_EXP_ULR_EXPORT GaussianView : public sibr::ViewBase
	{
		SIBR_CLASS_PTR(GaussianView);

	public:

		/**
		 * Constructor
		 * \param ibrScene The scene to use for rendering.
		 * \param render_w rendering width
		 * \param render_h rendering height
		 */
		GaussianView(const sibr::BasicIBRScene::Ptr& ibrScene, uint render_w, uint render_h, const char* file, bool* message_read, int sh_degree, bool white_bg = false, bool useInterop = true, int device = 0);

		/** Replace the current scene.
		 *\param newScene the new scene to render */
		void setScene(const sibr::BasicIBRScene::Ptr & newScene);

		/**
		 * Perform rendering. Called by the view manager or rendering mode.
		 * \param dst The destination rendertarget.
		 * \param eye The novel viewpoint.
		 */
		void onRenderIBR(sibr::IRenderTarget& dst, const sibr::Camera& eye) override;

		/**
		 * Update inputs (do nothing).
		 * \param input The inputs state.
		 */
		void onUpdate(Input& input) override;

		/**
		 * Update the GUI.
		 */
		void onGUI() override;

		/** \return a reference to the scene */
		const std::shared_ptr<sibr::BasicIBRScene> & getScene() const { return _scene; }

		virtual ~GaussianView() override;

		/**
		 * Update the view resolution
		*/
		void setResolution(const Vector2i& size) override;

        // Called once before rendering either eye, so both eyes share one time.
        void advanceTimeline();
        bool hasTimeline() const { return !_temporalFrames.empty(); }
        int temporalFrameCount() const { return _temporalFrameCount; }
        void setTemporalFrame(int frame);

        void onStereoFrame(const Camera& head) override;
        bool hasBlockLOD() const { return !_lodBlocks.empty(); }
        int activeGaussianCount() const { return count; }
        void selectBlockLOD(const Camera& camera);
        void drawBlockLODGUI();
        bool* _dontshow;

	protected:

		std::string currMode = "Splats";

		bool _cropping = false;
		sibr::Vector3f _boxmin, _boxmax, _scenemin, _scenemax;
		char _buff[512] = "cropped.ply";

		bool _fastCulling = true;
		int _device = 0;
		int _sh_degree = 3;

		int count;
		float* pos_cuda;
		float* rot_cuda;
		float* scale_cuda;
		float* opacity_cuda;
		float* shs_cuda;
		int* rect_cuda;

		GLuint imageBuffer = 0;
		cudaGraphicsResource_t imageBufferCuda;

		size_t allocdGeom = 0, allocdBinning = 0, allocdImg = 0;
		void* geomPtr = nullptr, * binningPtr = nullptr, * imgPtr = nullptr;
		std::function<char* (size_t N)> geomBufferFunc, binningBufferFunc, imgBufferFunc;

		float* view_cuda;
		float* proj_cuda;
		float* cam_pos_cuda;
		float* background_cuda;

		float _scalingModifier = 1.0f;
		GaussianData* gData;

		bool _use_interop = true;
		bool _interop_failed = false;
		std::vector<char> fallback_bytes;
		float* fallbackBufferCuda = nullptr;
		bool accepted = false;


		std::shared_ptr<sibr::BasicIBRScene> _scene; ///< The current scene.
		PointBasedRenderer::Ptr _pointbasedrenderer;
		BufferCopyRenderer* _copyRenderer;
		GaussianSurfaceRenderer* _gaussianRenderer;

        std::vector<float> _temporalFrames;
        std::vector<float> _temporalTimes;
        int _temporalFrameCount = 0;
        int _temporalFrame = -1;
        bool _temporalPlaying = true;
        bool _temporalLoop = true;
        float _temporalSpeed = 1.0f;
        float _temporalDuration = 5.0f;
        double _temporalClock = 0.0;
        std::chrono::steady_clock::time_point _temporalLast;
        std::string _temporalLastControl;
        struct LodCloud {
            int size = 0;
            std::vector<float> pos, rotation, scale, opacity, sh;
        };
        struct LodBlock {
            Vector3f minimum, maximum;
            std::vector<LodCloud> levels;
            int selected = -1;
        };
        std::vector<LodBlock> _lodBlocks;
        int _lodCapacity = 0;
        float _lodNear = 0.8f, _lodFar = 1.8f, _lodHysteresis = 0.1f;
        bool _lodStereoDriven = false;
        Vector3f _lodCamera = Vector3f::Zero();
        void loadBlockLOD(const char* path);
        void loadTimeline(const char* path);
        void drawTimelineGUI();
        void createImageBuffer();
		void destroyImageBuffer();
	};

} /*namespace sibr*/ 
