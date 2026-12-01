// Local PCVR placement adapter. The Gaussian model is never modified.
#pragma once
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <fstream>
#include <string>

namespace sibr {
class VRScenePlacement {
public:
    bool enabled = false;
    bool anchored = false;
    bool recenterPending = true;
    float unitsPerMetre = 1.f;
    float distanceMetres = 1.6f;
    float verticalOffsetMetres = 0.f;
    Eigen::Vector3f centre = Eigen::Vector3f::Zero();
    Eigen::Matrix3f sceneBasis = Eigen::Matrix3f::Identity();
    Eigen::Matrix3f trackingToScene = Eigen::Matrix3f::Identity();
    Eigen::Vector3f trackingOrigin = Eigen::Vector3f::Zero();

    bool load(const char* path) {
        if (!path || !*path) return false;
        std::ifstream input(path);
        std::string magic;
        Eigen::Vector3f up, back;
        input >> magic >> centre.x() >> centre.y() >> centre.z()
              >> up.x() >> up.y() >> up.z()
              >> back.x() >> back.y() >> back.z()
              >> unitsPerMetre >> distanceMetres;
        if (!input || magic != "SIBR_VR_PLACEMENT_V1" || !centre.allFinite()
            || !up.allFinite() || !back.allFinite()
            || !std::isfinite(unitsPerMetre) || unitsPerMetre <= 0.f
            || !std::isfinite(distanceMetres) || distanceMetres <= 0.f
            || up.norm() < 1.e-5f) return false;
        up.normalize();
        back -= up * up.dot(back);
        if (back.norm() < 1.e-5f) return false;
        back.normalize();
        const Eigen::Vector3f right = up.cross(back).normalized();
        sceneBasis.col(0) = right;
        sceneBasis.col(1) = back.cross(right).normalized();
        sceneBasis.col(2) = back;
        enabled = true;
        return true;
    }

    bool recenter(const Eigen::Vector3f& left, const Eigen::Vector3f& right,
                  const Eigen::Quaternionf& orientation) {
        if (!enabled || !left.allFinite() || !right.allFinite()
            || !orientation.coeffs().allFinite() || orientation.norm() < 1.e-5f) return false;
        // Preserve physical gravity. Recentring captures yaw, never head pitch/roll.
        Eigen::Vector3f forward = orientation.normalized() * Eigen::Vector3f(0.f, 0.f, -1.f);
        forward.y() = 0.f;
        if (forward.norm() < 1.e-4f) return false;
        forward.normalize();
        const Eigen::Vector3f up(0.f, 1.f, 0.f);
        const Eigen::Vector3f back = -forward;
        Eigen::Matrix3f trackingBasis;
        trackingBasis.col(0) = up.cross(back).normalized();
        trackingBasis.col(1) = up;
        trackingBasis.col(2) = back;
        trackingToScene = sceneBasis * trackingBasis.transpose();
        trackingOrigin = 0.5f * (left + right);
        anchored = true;
        recenterPending = false;
        return true;
    }

    Eigen::Vector3f position(const Eigen::Vector3f& eye) const {
        return centre + sceneBasis.col(2) * (distanceMetres * unitsPerMetre)
            - sceneBasis.col(1) * (verticalOffsetMetres * unitsPerMetre)
            + unitsPerMetre * trackingToScene * (eye - trackingOrigin);
    }

    Eigen::Quaternionf rotation(const Eigen::Quaternionf& eye) const {
        return Eigen::Quaternionf(trackingToScene * eye.normalized().toRotationMatrix()).normalized();
    }
};
} // namespace sibr
