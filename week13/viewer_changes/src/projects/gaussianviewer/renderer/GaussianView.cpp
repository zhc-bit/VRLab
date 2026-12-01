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

#include <projects/gaussianviewer/renderer/GaussianView.hpp>
#include <core/graphics/GUI.hpp>
#include <thread>
#include <boost/asio.hpp>
#include <rasterizer.h>
#include <imgui_internal.h>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <filesystem>
#include <cmath>

// Define the types and sizes that make up the contents of each Gaussian 
// in the trained model.
typedef sibr::Vector3f Pos;
template<int D>
struct SHs
{
	float shs[(D+1)*(D+1)*3];
};
struct Scale
{
	float scale[3];
};
struct Rot
{
	float rot[4];
};
template<int D>
struct RichPoint
{
	Pos pos;
	float n[3];
	SHs<D> shs;
	float opacity;
	Scale scale;
	Rot rot;
};

float sigmoid(const float m1)
{
	return 1.0f / (1.0f + exp(-m1));
}

float inverse_sigmoid(const float m1)
{
	return log(m1 / (1.0f - m1));
}

# define CUDA_SAFE_CALL_ALWAYS(A) \
A; \
cudaDeviceSynchronize(); \
if (cudaPeekAtLastError() != cudaSuccess) \
SIBR_ERR << cudaGetErrorString(cudaGetLastError());

#if DEBUG || _DEBUG
# define CUDA_SAFE_CALL(A) CUDA_SAFE_CALL_ALWAYS(A)
#else
# define CUDA_SAFE_CALL(A) A
#endif

// Load the Gaussians from the given file.
template<int D>
int loadPly(const char* filename,
	std::vector<Pos>& pos,
	std::vector<SHs<3>>& shs,
	std::vector<float>& opacities,
	std::vector<Scale>& scales,
	std::vector<Rot>& rot,
	sibr::Vector3f& minn,
	sibr::Vector3f& maxx)
{
	std::ifstream infile(filename, std::ios_base::binary);

	if (!infile.good())
		SIBR_ERR << "Unable to find model's PLY file, attempted:\n" << filename << std::endl;

	// "Parse" header (it has to be a specific format anyway)
	std::string buff;
	std::getline(infile, buff);
	std::getline(infile, buff);

	std::string dummy;
	std::getline(infile, buff);
	std::stringstream ss(buff);
	int count;
	ss >> dummy >> dummy >> count;

	// Output number of Gaussians contained
	SIBR_LOG << "Loading " << count << " Gaussian splats" << std::endl;

	while (std::getline(infile, buff))
		if (buff.compare("end_header") == 0)
			break;

	// Read all Gaussians at once (AoS)
	std::vector<RichPoint<D>> points(count);
	infile.read((char*)points.data(), count * sizeof(RichPoint<D>));

	// Resize our SoA data
	pos.resize(count);
	shs.resize(count);
	scales.resize(count);
	rot.resize(count);
	opacities.resize(count);

	// Gaussians are done training, they won't move anymore. Arrange
	// them according to 3D Morton order. This means better cache
	// behavior for reading Gaussians that end up in the same tile 
	// (close in 3D --> close in 2D).
	minn = sibr::Vector3f(FLT_MAX, FLT_MAX, FLT_MAX);
	maxx = -minn;
	for (int i = 0; i < count; i++)
	{
		maxx = maxx.cwiseMax(points[i].pos);
		minn = minn.cwiseMin(points[i].pos);
	}
	std::vector<std::pair<uint64_t, int>> mapp(count);
	for (int i = 0; i < count; i++)
	{
		sibr::Vector3f rel = (points[i].pos - minn).array() / (maxx - minn).array();
		sibr::Vector3f scaled = ((float((1 << 21) - 1)) * rel);
		sibr::Vector3i xyz = scaled.cast<int>();

		uint64_t code = 0;
		for (int i = 0; i < 21; i++) {
			code |= ((uint64_t(xyz.x() & (1 << i))) << (2 * i + 0));
			code |= ((uint64_t(xyz.y() & (1 << i))) << (2 * i + 1));
			code |= ((uint64_t(xyz.z() & (1 << i))) << (2 * i + 2));
		}

		mapp[i].first = code;
		mapp[i].second = i;
	}
	auto sorter = [](const std::pair < uint64_t, int>& a, const std::pair < uint64_t, int>& b) {
		return a.first < b.first;
	};
	std::sort(mapp.begin(), mapp.end(), sorter);

	// Move data from AoS to SoA
	int SH_N = (D + 1) * (D + 1);
	for (int k = 0; k < count; k++)
	{
		int i = mapp[k].second;
		pos[k] = points[i].pos;

		// Normalize quaternion
		float length2 = 0;
		for (int j = 0; j < 4; j++)
			length2 += points[i].rot.rot[j] * points[i].rot.rot[j];
		float length = sqrt(length2);
		for (int j = 0; j < 4; j++)
			rot[k].rot[j] = points[i].rot.rot[j] / length;

		// Exponentiate scale
		for(int j = 0; j < 3; j++)
			scales[k].scale[j] = exp(points[i].scale.scale[j]);

		// Activate alpha
		opacities[k] = sigmoid(points[i].opacity);

		shs[k].shs[0] = points[i].shs.shs[0];
		shs[k].shs[1] = points[i].shs.shs[1];
		shs[k].shs[2] = points[i].shs.shs[2];
		for (int j = 1; j < SH_N; j++)
		{
			shs[k].shs[j * 3 + 0] = points[i].shs.shs[(j - 1) + 3];
			shs[k].shs[j * 3 + 1] = points[i].shs.shs[(j - 1) + SH_N + 2];
			shs[k].shs[j * 3 + 2] = points[i].shs.shs[(j - 1) + 2 * SH_N + 1];
		}
	}
	return count;
}

void savePly(const char* filename,
	const std::vector<Pos>& pos,
	const std::vector<SHs<3>>& shs,
	const std::vector<float>& opacities,
	const std::vector<Scale>& scales,
	const std::vector<Rot>& rot,
	const sibr::Vector3f& minn,
	const sibr::Vector3f& maxx)
{
	// Read all Gaussians at once (AoS)
	int count = 0;
	for (int i = 0; i < pos.size(); i++)
	{
		if (pos[i].x() < minn.x() || pos[i].y() < minn.y() || pos[i].z() < minn.z() ||
			pos[i].x() > maxx.x() || pos[i].y() > maxx.y() || pos[i].z() > maxx.z())
			continue;
		count++;
	}
	std::vector<RichPoint<3>> points(count);

	// Output number of Gaussians contained
	SIBR_LOG << "Saving " << count << " Gaussian splats" << std::endl;

	std::ofstream outfile(filename, std::ios_base::binary);

	outfile << "ply\nformat binary_little_endian 1.0\nelement vertex " << count << "\n";

	std::string props1[] = { "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"};
	std::string props2[] = { "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3" };

	for (auto s : props1)
		outfile << "property float " << s << std::endl;
	for (int i = 0; i < 45; i++)
		outfile << "property float f_rest_" << i << std::endl;
	for (auto s : props2)
		outfile << "property float " << s << std::endl;
	outfile << "end_header" << std::endl;

	count = 0;
	for (int i = 0; i < pos.size(); i++)
	{
		if (pos[i].x() < minn.x() || pos[i].y() < minn.y() || pos[i].z() < minn.z() ||
			pos[i].x() > maxx.x() || pos[i].y() > maxx.y() || pos[i].z() > maxx.z())
			continue;
		points[count].pos = pos[i];
		points[count].rot = rot[i];
		// Exponentiate scale
		for (int j = 0; j < 3; j++)
			points[count].scale.scale[j] = log(scales[i].scale[j]);
		// Activate alpha
		points[count].opacity = inverse_sigmoid(opacities[i]);
		points[count].shs.shs[0] = shs[i].shs[0];
		points[count].shs.shs[1] = shs[i].shs[1];
		points[count].shs.shs[2] = shs[i].shs[2];
		for (int j = 1; j < 16; j++)
		{
			points[count].shs.shs[(j - 1) + 3] = shs[i].shs[j * 3 + 0];
			points[count].shs.shs[(j - 1) + 18] = shs[i].shs[j * 3 + 1];
			points[count].shs.shs[(j - 1) + 33] = shs[i].shs[j * 3 + 2];
		}
		count++;
	}
	outfile.write((char*)points.data(), sizeof(RichPoint<3>) * points.size());
}

namespace sibr
{
	// A simple copy renderer class. Much like the original, but this one
	// reads from a buffer instead of a texture and blits the result to
	// a render target. 
	class BufferCopyRenderer
	{

	public:

		BufferCopyRenderer()
		{
			_shader.init("CopyShader",
				sibr::loadFile(sibr::getShadersDirectory("gaussian") + "/copy.vert"),
				sibr::loadFile(sibr::getShadersDirectory("gaussian") + "/copy.frag"));

			_flip.init(_shader, "flip");
			_width.init(_shader, "width");
			_height.init(_shader, "height");
		}

		void process(uint bufferID, IRenderTarget& dst, int width, int height, bool disableTest = true)
		{
			if (disableTest)
				glDisable(GL_DEPTH_TEST);
			else
				glEnable(GL_DEPTH_TEST);

			_shader.begin();
			_flip.send();
			_width.send();
			_height.send();

			dst.clear();
			dst.bind();

			glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufferID);

			sibr::RenderUtility::renderScreenQuad();

			dst.unbind();
			_shader.end();
		}

		/** \return option to flip the texture when copying. */
		bool& flip() { return _flip.get(); }
		int& width() { return _width.get(); }
		int& height() { return _height.get(); }

	private:

		GLShader			_shader; 
		GLuniform<bool>		_flip = false; ///< Flip the texture when copying.
		GLuniform<int>		_width = 1000;
		GLuniform<int>		_height = 800;
	};
}

std::function<char* (size_t N)> resizeFunctional(void** ptr, size_t& S) {
	auto lambda = [ptr, &S](size_t N) {
		if (N > S)
		{
			if (*ptr)
				CUDA_SAFE_CALL(cudaFree(*ptr));
			CUDA_SAFE_CALL(cudaMalloc(ptr, 2 * N));
			S = 2 * N;
		}
		return reinterpret_cast<char*>(*ptr);
	};
	return lambda;
}

sibr::GaussianView::GaussianView(const sibr::BasicIBRScene::Ptr & ibrScene, uint render_w, uint render_h, const char* file, bool* messageRead, int sh_degree, bool white_bg, bool useInterop, int device) :
	_scene(ibrScene),
	_dontshow(messageRead),
	_sh_degree(sh_degree),
	sibr::ViewBase(render_w, render_h)
{
	int num_devices;
	CUDA_SAFE_CALL_ALWAYS(cudaGetDeviceCount(&num_devices));
	_device = device;
	if (device >= num_devices)
	{
		if (num_devices == 0)
			SIBR_ERR << "No CUDA devices detected!";
		else
			SIBR_ERR << "Provided device index exceeds number of available CUDA devices!";
	}
	CUDA_SAFE_CALL_ALWAYS(cudaSetDevice(device));
	cudaDeviceProp prop;
	CUDA_SAFE_CALL_ALWAYS(cudaGetDeviceProperties(&prop, device));
	if (prop.major < 7)
	{
		SIBR_ERR << "Sorry, need at least compute capability 7.0+!";
	}

	_pointbasedrenderer.reset(new PointBasedRenderer());
	_copyRenderer = new BufferCopyRenderer();
    _copyRenderer->width() = render_w;
    _copyRenderer->height() = render_h;
	_copyRenderer->flip() = true;
	_copyRenderer->width() = _resolution.x();
	_copyRenderer->height() = _resolution.y();

	std::vector<uint> imgs_ulr;
	const auto & cams = ibrScene->cameras()->inputCameras();
	for(size_t cid = 0; cid < cams.size(); ++cid) {
		if(cams[cid]->isActive()) {
			imgs_ulr.push_back(uint(cid));
		}
	}
	_scene->cameras()->debugFlagCameraAsUsed(imgs_ulr);

	// Load the PLY data (AoS) to the GPU (SoA)
	std::vector<Pos> pos;
	std::vector<Rot> rot;
	std::vector<Scale> scale;
	std::vector<float> opacity;
	std::vector<SHs<3>> shs;
	if (sh_degree == 0)
	{
		count = loadPly<0>(file, pos, shs, opacity, scale, rot, _scenemin, _scenemax);
	}
	else if (sh_degree == 1)
	{
		count = loadPly<1>(file, pos, shs, opacity, scale, rot, _scenemin, _scenemax);
	}
	else if (sh_degree == 2)
	{
		count = loadPly<2>(file, pos, shs, opacity, scale, rot, _scenemin, _scenemax);
	}
	else if (sh_degree == 3)
	{
		count = loadPly<3>(file, pos, shs, opacity, scale, rot, _scenemin, _scenemax);
	}

	_boxmin = _scenemin;
	_boxmax = _scenemax;

	int P = count;

	// Allocate and fill the GPU data
	CUDA_SAFE_CALL_ALWAYS(cudaMalloc((void**)&pos_cuda, sizeof(Pos) * P));
	CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(pos_cuda, pos.data(), sizeof(Pos) * P, cudaMemcpyHostToDevice));
	CUDA_SAFE_CALL_ALWAYS(cudaMalloc((void**)&rot_cuda, sizeof(Rot) * P));
	CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(rot_cuda, rot.data(), sizeof(Rot) * P, cudaMemcpyHostToDevice));
	CUDA_SAFE_CALL_ALWAYS(cudaMalloc((void**)&shs_cuda, sizeof(SHs<3>) * P));
	CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(shs_cuda, shs.data(), sizeof(SHs<3>) * P, cudaMemcpyHostToDevice));
	CUDA_SAFE_CALL_ALWAYS(cudaMalloc((void**)&opacity_cuda, sizeof(float) * P));
	CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(opacity_cuda, opacity.data(), sizeof(float) * P, cudaMemcpyHostToDevice));
	CUDA_SAFE_CALL_ALWAYS(cudaMalloc((void**)&scale_cuda, sizeof(Scale) * P));
	CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(scale_cuda, scale.data(), sizeof(Scale) * P, cudaMemcpyHostToDevice));

	// Create space for view parameters
	CUDA_SAFE_CALL_ALWAYS(cudaMalloc((void**)&view_cuda, sizeof(sibr::Matrix4f)));
	CUDA_SAFE_CALL_ALWAYS(cudaMalloc((void**)&proj_cuda, sizeof(sibr::Matrix4f)));
	CUDA_SAFE_CALL_ALWAYS(cudaMalloc((void**)&cam_pos_cuda, 3 * sizeof(float)));
	CUDA_SAFE_CALL_ALWAYS(cudaMalloc((void**)&background_cuda, 3 * sizeof(float)));
	CUDA_SAFE_CALL_ALWAYS(cudaMalloc((void**)&rect_cuda, 2 * P * sizeof(int)));

	float bg[3] = { white_bg ? 1.f : 0.f, white_bg ? 1.f : 0.f, white_bg ? 1.f : 0.f };
	CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(background_cuda, bg, 3 * sizeof(float), cudaMemcpyHostToDevice));

	gData = new GaussianData(P, 
		(float*)pos.data(),
		(float*)rot.data(),
		(float*)scale.data(),
		opacity.data(),
		(float*)shs.data());

	_gaussianRenderer = new GaussianSurfaceRenderer();

	createImageBuffer();
	geomBufferFunc = resizeFunctional(&geomPtr, allocdGeom);
	binningBufferFunc = resizeFunctional(&binningPtr, allocdBinning);
    imgBufferFunc = resizeFunctional(&imgPtr, allocdImg);
    const char* sequence = std::getenv("SIBR_4D_SEQUENCE");
    if (sequence && *sequence) loadTimeline(sequence);
    const char* lod = std::getenv("SIBR_BLOCK_LOD");
    if (lod && *lod) loadBlockLOD(lod);
}

void sibr::GaussianView::setResolution(const Vector2i &size)
{
	if (size != getResolution())
	{
		SIBR_LOG << "Set resolution => " << size << std::endl;
		ViewBase::setResolution(size);
		destroyImageBuffer();
		createImageBuffer();

		_copyRenderer->width() = _resolution.x();
		_copyRenderer->height() = _resolution.y();
	}
}

void sibr::GaussianView::createImageBuffer()
{
	// Create GL buffer ready for CUDA/GL interop
	glCreateBuffers(1, &imageBuffer);
	glNamedBufferStorage(imageBuffer, _resolution.x() * _resolution.y() * 3 * sizeof(float), nullptr, GL_DYNAMIC_STORAGE_BIT);

	if (_use_interop)
	{
		if (cudaPeekAtLastError() != cudaSuccess)
		{
			SIBR_ERR << "A CUDA error occurred in setup:" << cudaGetErrorString(cudaGetLastError()) << ". Please rerun in Debug to find the exact line!";
		}
		cudaGraphicsGLRegisterBuffer(&imageBufferCuda, imageBuffer, cudaGraphicsRegisterFlagsWriteDiscard);
		_use_interop &= (cudaGetLastError() == cudaSuccess);
	}
	if (!_use_interop)
	{
		fallback_bytes.resize(_resolution.x() * _resolution.y() * 3 * sizeof(float));
		cudaMalloc(&fallbackBufferCuda, fallback_bytes.size());
		_interop_failed = true;
	}
}

void sibr::GaussianView::destroyImageBuffer()
{
	if (_use_interop)
	{
		cudaGraphicsUnregisterResource(imageBufferCuda);
	}
	else
	{
		cudaFree(fallbackBufferCuda);
	}
	glDeleteBuffers(1, &imageBuffer);
	imageBuffer = 0;
}

void sibr::GaussianView::setScene(const sibr::BasicIBRScene::Ptr & newScene)
{
	_scene = newScene;

	// Tell the scene we are a priori using all active cameras.
	std::vector<uint> imgs_ulr;
	const auto & cams = newScene->cameras()->inputCameras();
	for (size_t cid = 0; cid < cams.size(); ++cid) {
		if (cams[cid]->isActive()) {
			imgs_ulr.push_back(uint(cid));
		}
	}
	_scene->cameras()->debugFlagCameraAsUsed(imgs_ulr);
}

void sibr::GaussianView::onRenderIBR(sibr::IRenderTarget & dst, const sibr::Camera & eye)
{
    if (!_lodStereoDriven && hasBlockLOD()) selectBlockLOD(eye);
	if (currMode == "Ellipsoids")
	{
		_gaussianRenderer->process(count, *gData, eye, dst, 0.2f);
	}
	else if (currMode == "Initial Points")
	{
		_pointbasedrenderer->process(_scene->proxies()->proxy(), eye, dst);
	}
	else
	{
		// Convert view and projection to target coordinate system
		auto view_mat = eye.view();
		auto proj_mat = eye.viewproj();
		view_mat.row(1) *= -1;
		view_mat.row(2) *= -1;
		proj_mat.row(1) *= -1;

		// Compute additional view parameters
		float tan_fovy = tan(eye.fovy() * 0.5f);
		float tan_fovx = tan_fovy * eye.aspect();

		// Copy frame-dependent data to GPU
		CUDA_SAFE_CALL(cudaMemcpy(view_cuda, view_mat.data(), sizeof(sibr::Matrix4f), cudaMemcpyHostToDevice));
		CUDA_SAFE_CALL(cudaMemcpy(proj_cuda, proj_mat.data(), sizeof(sibr::Matrix4f), cudaMemcpyHostToDevice));
		CUDA_SAFE_CALL(cudaMemcpy(cam_pos_cuda, &eye.position(), sizeof(float) * 3, cudaMemcpyHostToDevice));

		float* image_cuda = nullptr;
		if (!_interop_failed)
		{
			// Map OpenGL buffer resource for use with CUDA
			size_t bytes;
			CUDA_SAFE_CALL(cudaGraphicsMapResources(1, &imageBufferCuda));
			CUDA_SAFE_CALL(cudaGraphicsResourceGetMappedPointer((void**)&image_cuda, &bytes, imageBufferCuda));
		}
		else
		{
			image_cuda = fallbackBufferCuda;
		}

		// Rasterize
		int* rects = _fastCulling ? rect_cuda : nullptr;
		float* boxmin = _cropping ? (float*)&_boxmin : nullptr;
		float* boxmax = _cropping ? (float*)&_boxmax : nullptr;
		CudaRasterizer::Rasterizer::forward(
			geomBufferFunc,
			binningBufferFunc,
			imgBufferFunc,
			count, _sh_degree, 16,
			background_cuda,
			_resolution.x(), _resolution.y(),
			pos_cuda,
			shs_cuda,
			nullptr,
			opacity_cuda,
			scale_cuda,
			_scalingModifier,
			rot_cuda,
			nullptr,
			view_cuda,
			proj_cuda,
			cam_pos_cuda,
			tan_fovx,
			tan_fovy,
			false,
			image_cuda,
			nullptr,
			rects,
			boxmin,
			boxmax
		);

		if (!_interop_failed)
		{
			// Unmap OpenGL resource for use with OpenGL
			CUDA_SAFE_CALL(cudaGraphicsUnmapResources(1, &imageBufferCuda));
		}
		else
		{
			CUDA_SAFE_CALL(cudaMemcpy(fallback_bytes.data(), fallbackBufferCuda, fallback_bytes.size(), cudaMemcpyDeviceToHost));
			glNamedBufferSubData(imageBuffer, 0, fallback_bytes.size(), fallback_bytes.data());
		}
		// Copy image contents to framebuffer
		_copyRenderer->process(imageBuffer, dst, _resolution.x(), _resolution.y());
	}

	if (cudaPeekAtLastError() != cudaSuccess)
	{
		SIBR_ERR << "A CUDA error occurred during rendering:" << cudaGetErrorString(cudaGetLastError()) << ". Please rerun in Debug to find the exact line!";
	}
}

void sibr::GaussianView::onUpdate(Input & input)
{
}

void sibr::GaussianView::onGUI()
{
	drawTimelineGUI();
    drawBlockLODGUI();
	// Generate and update UI elements
	const std::string guiName = "3D Gaussians";
	if (ImGui::Begin(guiName.c_str())) 
	{
		if (!hasBlockLOD() && ImGui::BeginCombo("Render Mode", currMode.c_str()))
		{
			if (ImGui::Selectable("Splats"))
				currMode = "Splats";
			if (ImGui::Selectable("Initial Points"))
				currMode = "Initial Points";
			if (ImGui::Selectable("Ellipsoids"))
				currMode = "Ellipsoids";
			ImGui::EndCombo();
		}
	}
	if (currMode == "Splats")
	{
		ImGui::SliderFloat("Scaling Modifier", &_scalingModifier, 0.001f, 1.0f);
	}
	ImGui::Checkbox("Fast culling", &_fastCulling);

	ImGui::Checkbox("Crop Box", &_cropping);
	if (_cropping)
	{
		ImGui::SliderFloat("Box Min X", &_boxmin.x(), _scenemin.x(), _scenemax.x());
		ImGui::SliderFloat("Box Min Y", &_boxmin.y(), _scenemin.y(), _scenemax.y());
		ImGui::SliderFloat("Box Min Z", &_boxmin.z(), _scenemin.z(), _scenemax.z());
		ImGui::SliderFloat("Box Max X", &_boxmax.x(), _scenemin.x(), _scenemax.x());
		ImGui::SliderFloat("Box Max Y", &_boxmax.y(), _scenemin.y(), _scenemax.y());
		ImGui::SliderFloat("Box Max Z", &_boxmax.z(), _scenemin.z(), _scenemax.z());
		ImGui::InputText("File", _buff, 512);
		if (ImGui::Button("Save"))
		{
			std::vector<Pos> pos(count);
			std::vector<Rot> rot(count);
			std::vector<float> opacity(count);
			std::vector<SHs<3>> shs(count);
			std::vector<Scale> scale(count);
			CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(pos.data(), pos_cuda, sizeof(Pos) * count, cudaMemcpyDeviceToHost));
			CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(rot.data(), rot_cuda, sizeof(Rot) * count, cudaMemcpyDeviceToHost));
			CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(opacity.data(), opacity_cuda, sizeof(float) * count, cudaMemcpyDeviceToHost));
			CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(shs.data(), shs_cuda, sizeof(SHs<3>) * count, cudaMemcpyDeviceToHost));
			CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(scale.data(), scale_cuda, sizeof(Scale) * count, cudaMemcpyDeviceToHost));
			savePly(_buff, pos, shs, opacity, scale, rot, _boxmin, _boxmax);
		}
	}

	ImGui::End();

	if(!*_dontshow && !accepted && _interop_failed)
		ImGui::OpenPopup("Error Using Interop");

	if (!*_dontshow && !accepted && _interop_failed && ImGui::BeginPopupModal("Error Using Interop", NULL, ImGuiWindowFlags_AlwaysAutoResize)) {
		ImGui::SetItemDefaultFocus();
		ImGui::SetWindowFontScale(2.0f);
		ImGui::Text("This application tries to use CUDA/OpenGL interop.\n"\
			" It did NOT work for your current configuration.\n"\
			" For highest performance, OpenGL and CUDA must run on the same\n"\
			" GPU on an OS that supports interop.You can try to pass a\n"\
			" non-zero index via --device on a multi-GPU system, and/or try\n" \
			" attaching the monitors to the main CUDA card.\n"\
			" On a laptop with one integrated and one dedicated GPU, you can try\n"\
			" to set the preferred GPU via your operating system.\n\n"\
			" FALLING BACK TO SLOWER RENDERING WITH CPU ROUNDTRIP\n");

		ImGui::Separator();

		if (ImGui::Button("  OK  ")) {
			ImGui::CloseCurrentPopup();
			accepted = true;
		}
		ImGui::SameLine();
		ImGui::Checkbox("Don't show this message again", _dontshow);
		ImGui::EndPopup();
	}
}

sibr::GaussianView::~GaussianView()
{
	// Cleanup
	cudaFree(pos_cuda);
	cudaFree(rot_cuda);
	cudaFree(scale_cuda);
	cudaFree(opacity_cuda);
	cudaFree(shs_cuda);

	cudaFree(view_cuda);
	cudaFree(proj_cuda);
	cudaFree(cam_pos_cuda);
	cudaFree(background_cuda);
	cudaFree(rect_cuda);

	if (!_interop_failed)
	{
		cudaGraphicsUnregisterResource(imageBufferCuda);
	}
	else
	{
		cudaFree(fallbackBufferCuda);
	}
	glDeleteBuffers(1, &imageBuffer);

	if (geomPtr)
		cudaFree(geomPtr);
	if (binningPtr)
		cudaFree(binningPtr);
	if (imgPtr)
		cudaFree(imgPtr);

	delete _copyRenderer;
}

void sibr::GaussianView::loadTimeline(const char* path)
{
    std::ifstream in(path, std::ios::binary);
    char magic[8]; uint32_t version, n, degree, frames; float fps, duration;
    in.read(magic,8); in.read((char*)&version,4); in.read((char*)&n,4);
    in.read((char*)&degree,4); in.read((char*)&frames,4);
    in.read((char*)&fps,4); in.read((char*)&duration,4);
    if (!in || std::memcmp(magic,"GS4DLAB1",8) || version!=1 || n!=(uint32_t)count || degree!=3 || frames<2 || frames>1000 || !std::isfinite(duration) || duration<=0)
        SIBR_ERR << "Invalid Week12 temporal sequence header: " << path;
    size_t floats = size_t(n)*59*frames;
    if (floats > size_t(1500)*1024*1024/sizeof(float))
        SIBR_ERR << "Temporal sequence exceeds 1500 MiB CPU limit. Export fewer frames.";
    _temporalTimes.resize(frames);
    _temporalFrames.resize(floats);
    in.read((char*)_temporalTimes.data(),frames*sizeof(float));
    in.read((char*)_temporalFrames.data(),floats*sizeof(float));
    if (!in) SIBR_ERR << "Incomplete Week12 temporal sequence: " << path;
    for (float v:_temporalTimes) if (!std::isfinite(v)) SIBR_ERR << "Invalid timestamp";
    _temporalFrameCount = (int)frames;
    _temporalDuration = duration;
    _temporalLast = std::chrono::steady_clock::now();
    setTemporalFrame(0);
    SIBR_LOG << "4D playback ready: " << frames << " frames, " << n << " Gaussians; same timestamp for both eyes." << std::endl;
}
void sibr::GaussianView::setTemporalFrame(int frame)
{
    if (!hasTimeline()) return;
    frame=std::max(0,std::min(frame,_temporalFrameCount-1));
    if (frame==_temporalFrame) return;
    const float* p=_temporalFrames.data()+size_t(frame)*count*59;
    CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(pos_cuda,p,sizeof(float)*count*3,cudaMemcpyHostToDevice)); p+=count*3;
    CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(rot_cuda,p,sizeof(float)*count*4,cudaMemcpyHostToDevice)); p+=count*4;
    CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(scale_cuda,p,sizeof(float)*count*3,cudaMemcpyHostToDevice)); p+=count*3;
    CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(opacity_cuda,p,sizeof(float)*count,cudaMemcpyHostToDevice)); p+=count;
    CUDA_SAFE_CALL_ALWAYS(cudaMemcpy(shs_cuda,p,sizeof(float)*count*48,cudaMemcpyHostToDevice));
    _temporalFrame=frame;
    SIBR_LOG << "4D frame=" << frame << " t=" << _temporalTimes[frame] << " playing=" << _temporalPlaying << std::endl;
}
void sibr::GaussianView::advanceTimeline()
{
    if (!hasTimeline()) return;
    auto now=std::chrono::steady_clock::now();
    double dt=std::chrono::duration<double>(now-_temporalLast).count();
    _temporalLast=now;
    // This private/public file interface uses the same state as the GUI controls.
    const char* control=std::getenv("SIBR_4D_CONTROL");
    if (control && *control) {
        std::ifstream in(control); std::string line;
        if (std::getline(in,line) && line!=_temporalLastControl) {
            std::stringstream ss(line); std::string id,action; float t=0, speed=1;
            if (ss>>id>>action>>t>>speed) {
                if ((action=="pause" || action=="play") && std::isfinite(t) && std::isfinite(speed)) {
                    _temporalPlaying=(action=="play");
                    _temporalSpeed=std::max(0.25f,std::min(speed,2.0f));
                    _temporalClock=std::max(0.0f,std::min(t,1.0f))*_temporalDuration;
                    setTemporalFrame((int)std::round(_temporalClock/_temporalDuration*(_temporalFrameCount-1)));
                    SIBR_LOG << "4D control " << action << " t=" << t << " speed=" << speed << std::endl;
                    dt=0;
                }
                _temporalLastControl=line;
            }
        }
    }
    if (_temporalPlaying) {
        _temporalClock+=std::min(dt,0.25)*_temporalSpeed;
        // Hold the final sampled pose for one interval before looping.
        double period=_temporalDuration*double(_temporalFrameCount)/(_temporalFrameCount-1);
        if (_temporalLoop && _temporalClock>=period) _temporalClock=std::fmod(_temporalClock,period);
        if (!_temporalLoop && _temporalClock>=_temporalDuration) { _temporalClock=_temporalDuration; _temporalPlaying=false; }
        setTemporalFrame((int)std::floor(std::min(_temporalClock/_temporalDuration,1.0)*(_temporalFrameCount-1)+1e-6));
    }
}
void sibr::GaussianView::drawTimelineGUI()
{
    if (!hasTimeline()) return;
    if (ImGui::Begin("4D Playback")) {
        ImGui::Text("Frame %d / %d    Time t %.3f",_temporalFrame+1,_temporalFrameCount,_temporalTimes[_temporalFrame]);
        ImGui::Text("t: normalized motion time, 0=start, 1=end");
        if (ImGui::Button(_temporalPlaying ? "Pause" : "Play")) _temporalPlaying=!_temporalPlaying;
        ImGui::SameLine();
        if (ImGui::Button("Restart")) { _temporalClock=0; setTemporalFrame(0); }
        float t=(float)std::min(_temporalClock/_temporalDuration,1.0);
        if (ImGui::SliderFloat("Time t",&t,0.0f,1.0f,"%.3f")) {
            _temporalPlaying=false; _temporalClock=t*_temporalDuration;
            setTemporalFrame((int)std::round(t*(_temporalFrameCount-1)));
        }
        if (ImGui::Button("Previous frame")) {
            _temporalPlaying=false; setTemporalFrame(_temporalFrame-1);
            _temporalClock=double(_temporalFrame)/(_temporalFrameCount-1)*_temporalDuration;
        }
        ImGui::SameLine();
        if (ImGui::Button("Next frame")) {
            _temporalPlaying=false; setTemporalFrame(_temporalFrame+1);
            _temporalClock=double(_temporalFrame)/(_temporalFrameCount-1)*_temporalDuration;
        }
        ImGui::SliderFloat("Playback speed",&_temporalSpeed,0.25f,2.0f,"%.2fx");
        ImGui::Checkbox("Loop",&_temporalLoop);
        ImGui::Text("Playback FPS is motion sampling, not VR rendering FPS.");
        ImGui::Text("Pause freezes the motion; view/head tracking stays active.");
    }
    ImGui::End();
}

void sibr::GaussianView::loadBlockLOD(const char* filename) {
    std::ifstream input(filename); std::string magic; int blocks = 0;
    input >> magic >> blocks >> _lodNear >> _lodFar >> _lodHysteresis;
    if (!input || magic != "SIBR_BLOCK_LOD_V1" || blocks < 2 || blocks > 64 ||
        !std::isfinite(_lodNear) || !std::isfinite(_lodFar) || _lodNear <= 0 ||
        _lodFar <= _lodNear || _lodHysteresis < 0 || _lodHysteresis >= (_lodFar-_lodNear)/2)
        SIBR_ERR << "Invalid block LOD manifest";
    _lodCapacity = count; int fullCount = 0;
    const auto base = std::filesystem::path(filename).parent_path();
    for (int b=0;b<blocks;b++) {
        LodBlock block;
        input >> block.minimum.x() >> block.minimum.y() >> block.minimum.z()
              >> block.maximum.x() >> block.maximum.y() >> block.maximum.z();
        if (!input || !block.minimum.allFinite() || !block.maximum.allFinite() ||
            (block.maximum.array() < block.minimum.array()).any()) SIBR_ERR << "Invalid LOD bounds";
        for (int l=0;l<3;l++) {
            std::string relative; input >> relative;
            const auto path=(base/std::filesystem::path(relative)).lexically_normal();
            std::vector<Pos> p;std::vector<SHs<3>> sh;std::vector<float> opacity;
            std::vector<Scale> scale;std::vector<Rot> rotation;Vector3f lo,hi;
            LodCloud cloud; cloud.size=loadPly<3>(path.string().c_str(),p,sh,opacity,scale,rotation,lo,hi);
            if (cloud.size<=0 || (l>0 && cloud.size>block.levels[l-1].size)) SIBR_ERR << "LOD counts must be nonempty and decrease";
            auto pf=reinterpret_cast<const float*>(p.data());cloud.pos.assign(pf,pf+cloud.size*3);
            auto rf=reinterpret_cast<const float*>(rotation.data());cloud.rotation.assign(rf,rf+cloud.size*4);
            auto sf=reinterpret_cast<const float*>(scale.data());cloud.scale.assign(sf,sf+cloud.size*3);
            auto hf=reinterpret_cast<const float*>(sh.data());cloud.sh.assign(hf,hf+cloud.size*48);
            cloud.opacity=std::move(opacity);block.levels.push_back(std::move(cloud));
        }
        fullCount+=block.levels[0].size;_lodBlocks.push_back(std::move(block));
    }
    if (!input || (fullCount<=0 || fullCount>_lodCapacity)) SIBR_ERR << "LOD highest detail must not exceed original merged model count";
    SIBR_LOG << "Loaded " << blocks << " blocks with three distance-dependent LOD levels." << std::endl;
}
void sibr::GaussianView::onStereoFrame(const Camera& head) {
    _lodStereoDriven=true;
    if (hasBlockLOD()) selectBlockLOD(head);
}
void sibr::GaussianView::selectBlockLOD(const Camera& camera) {
    if (!hasBlockLOD()) return;
    _lodCamera=camera.position(); bool changed=false;
    for (auto& block:_lodBlocks) {
        const Vector3f nearest=_lodCamera.cwiseMax(block.minimum).cwiseMin(block.maximum);
        const float d=(_lodCamera-nearest).norm(); int level=block.selected;
        if (level<0) level=(d<_lodNear?0:(d<_lodFar?1:2));
        else if (level==0) {if (d>_lodFar+_lodHysteresis)level=2;else if(d>_lodNear+_lodHysteresis)level=1;}
        else if (level==1) {if (d<_lodNear-_lodHysteresis)level=0;else if(d>_lodFar+_lodHysteresis)level=2;}
        else {if(d<_lodNear-_lodHysteresis)level=0;else if(d<_lodFar-_lodHysteresis)level=1;}
        if (level!=block.selected) {block.selected=level;changed=true;}
    }
    if (!changed) return;
    int offset=0;
    // Upload only the selected representation. Allocation capacity is held stable
    // so crossing a threshold does not reallocate GPU memory or render both levels.
    for (const auto& block:_lodBlocks) {
        const auto& c=block.levels[block.selected];
        CUDA_SAFE_CALL(cudaMemcpy(pos_cuda+offset*3,c.pos.data(),c.size*3*sizeof(float),cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemcpy(rot_cuda+offset*4,c.rotation.data(),c.size*4*sizeof(float),cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemcpy(scale_cuda+offset*3,c.scale.data(),c.size*3*sizeof(float),cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemcpy(shs_cuda+offset*48,c.sh.data(),c.size*48*sizeof(float),cudaMemcpyHostToDevice));
        CUDA_SAFE_CALL(cudaMemcpy(opacity_cuda+offset,c.opacity.data(),c.size*sizeof(float),cudaMemcpyHostToDevice));
        offset+=c.size;
    }
    count=offset;cudaDeviceSynchronize();
    SIBR_LOG << "LOD active Gaussians: " << count << "/" << _lodCapacity << "; levels:";
    for(const auto& block:_lodBlocks) std::cout << " " << block.selected;
    std::cout << std::endl;
}
void sibr::GaussianView::drawBlockLODGUI() {
    if (!hasBlockLOD()) return;
    if (ImGui::Begin("Building LOD")) {
        ImGui::Text("Active Gaussians: %d / %d",count,_lodCapacity);
        ImGui::Text("0 = detailed   1 = medium   2 = simplified");
        ImGui::TextWrapped("Levels change with the distance to each block. Both eyes use the same selection.");
        for(size_t b=0;b<_lodBlocks.size();b++) ImGui::Text("Block %d: LOD %d",int(b),_lodBlocks[b].selected);
    }
    ImGui::End();
}
