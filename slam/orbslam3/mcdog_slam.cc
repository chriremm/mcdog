// Live monocular ORB-SLAM3 on the robot (docs/slam.md).
//
//   mcdog_slam <vocabulary> <settings.yaml> [source=http://127.0.0.1:8081/stream.mjpg?fps=20] [out_dir=.]
//
// source: the camera service's MJPEG stream (it owns the camera, docs/camera.md), a /dev/videoN, or a
// folder with images/<t_ns>.jpg + times.txt (played back in real time). No viewer (the Pi has no screen).
//
// Every frame goes out as one JSON line over UDP to 127.0.0.1:9870 (slam_node / web app):
//   {"t":..,"state":2,"tracked":180,"kf":34,"mp":2100,"map":0,"big":0,"ms":21.3,
//    "pose":[x,y,z,qx,qy,qz,qw]}     camera in the SLAM world (ORB-SLAM3: x right, y down, z forward
//                                    of the first keyframe; unknown scale with one camera)
// and every 2 s the map points as {"points":[[x,y,z],...]} (up to 4000, in pieces of 500).
// frames.csv, the trajectory and the map points are written to out_dir at the end.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <KeyFrame.h>
#include <Map.h>
#include <MapPoint.h>
#include <System.h>

static std::atomic<bool> g_stop{false};
static void on_signal(int) { g_stop = true; }

struct Udp {
    int fd = -1;
    sockaddr_in to{};
    explicit Udp(int port) {
        fd = socket(AF_INET, SOCK_DGRAM, 0);
        to.sin_family = AF_INET;
        to.sin_port = htons(port);
        inet_pton(AF_INET, "127.0.0.1", &to.sin_addr);
    }
    void send(const std::string &s) const {
        if (fd >= 0) sendto(fd, s.data(), s.size(), 0, (const sockaddr *)&to, sizeof(to));
    }
};

int main(int argc, char **argv) {
    if (argc < 3) {
        std::cerr << "usage: mcdog_slam vocabulary settings [source] [out_dir]\n";
        return 1;
    }
    const std::string src = argc > 3 ? argv[3] : "http://127.0.0.1:8081/stream.mjpg?fps=20";
    const std::string out = argc > 4 ? argv[4] : ".";
    const int port = getenv("MCDOG_SLAM_PORT") ? std::stoi(getenv("MCDOG_SLAM_PORT")) : 9870;

    struct stat sb;
    const bool folder = stat(src.c_str(), &sb) == 0 && S_ISDIR(sb.st_mode);
    std::vector<long long> stamps;
    size_t next = 0;
    cv::VideoCapture cap;
    if (folder) {
        std::ifstream tf(src + "/times.txt");
        for (long long v; tf >> v;) stamps.push_back(v);
        std::cout << "dataset " << src << ": " << stamps.size() << " frames" << std::endl;
    } else {
        // the MJPEG stream needs FFmpeg's demuxer; a device goes through V4L2
        const bool dev = src.rfind("/dev/", 0) == 0;
        for (int tries = 0; !cap.isOpened() && !g_stop; tries++) {
            cap.open(src, dev ? cv::CAP_V4L2 : cv::CAP_FFMPEG);
            if (!cap.isOpened()) {
                if (tries == 0) std::cerr << "no picture from " << src << " (camera service running?), trying again" << std::endl;
                std::this_thread::sleep_for(std::chrono::seconds(2));
            }
        }
        cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    ORB_SLAM3::System SLAM(argv[1], argv[2], ORB_SLAM3::System::MONOCULAR, false);
    Udp udp(port);

    std::ofstream log(out + "/frames.csv");
    log << "t,state,n_tracked,track_ms,map_id,n_kf,n_mp,big_change,x,y,z,qx,qy,qz,qw\n" << std::fixed << std::setprecision(5);
    const auto t0 = std::chrono::steady_clock::now();
    auto tlog = t0, tpts = t0;
    int frames = 0, last_state = -2;
    double sum_ms = 0;
    ORB_SLAM3::Map *last_map = nullptr;
    cv::Mat im, gray;
    while (!g_stop && !SLAM.isShutDown()) {
        double t;
        if (folder) {
            if (next >= stamps.size()) break;
            t = (stamps[next] - stamps[0]) * 1e-9;
            im = cv::imread(src + "/images/" + std::to_string(stamps[next++]) + ".jpg", cv::IMREAD_GRAYSCALE);
            const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (t > wall) std::this_thread::sleep_for(std::chrono::duration<double>(t - wall));
        } else {
            if (!cap.read(im) || im.empty()) {   // the camera service restarted: open again
                std::cerr << "stream ended, reconnecting" << std::endl;
                cap.release();
                std::this_thread::sleep_for(std::chrono::seconds(1));
                cap.open(src, cv::CAP_FFMPEG);
                continue;
            }
            t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        if (im.empty()) continue;
        if (im.channels() == 3) { cv::cvtColor(im, gray, cv::COLOR_BGR2GRAY); im = gray; }

        const auto a = std::chrono::steady_clock::now();
        Sophus::SE3f Tcw = SLAM.TrackMonocular(im, t);
        const auto b = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(b - a).count();

        const int st = SLAM.GetTrackingState();
        int ntr = 0;
        ORB_SLAM3::Map *map = nullptr;
        for (auto *mp : SLAM.GetTrackedMapPoints())
            if (mp && !mp->isBad()) { ntr++; if (!map) map = mp->GetMap(); }
        if (map) last_map = map;
        const bool big = SLAM.MapChanged();
        const long nkf = map ? (long)map->KeyFramesInMap() : 0, nmp = map ? (long)map->MapPointsInMap() : 0;

        std::ostringstream js;
        js << std::fixed << std::setprecision(4) << "{\"t\":" << t << ",\"state\":" << st << ",\"tracked\":" << ntr
           << ",\"kf\":" << nkf << ",\"mp\":" << nmp << ",\"map\":" << (map ? (long)map->GetId() : -1)
           << ",\"big\":" << (big ? 1 : 0) << ",\"ms\":" << std::setprecision(1) << ms;
        log << t << "," << st << "," << ntr << "," << ms << "," << (map ? (long)map->GetId() : -1) << "," << nkf << ","
            << nmp << "," << (big ? 1 : 0);
        if (st == ORB_SLAM3::Tracking::OK) {
            const Sophus::SE3f Twc = Tcw.inverse();
            const Eigen::Vector3f c = Twc.translation();
            const Eigen::Quaternionf q = Twc.unit_quaternion();
            js << std::setprecision(4) << ",\"pose\":[" << c.x() << "," << c.y() << "," << c.z() << "," << q.x() << ","
               << q.y() << "," << q.z() << "," << q.w() << "]";
            log << "," << c.x() << "," << c.y() << "," << c.z() << "," << q.x() << "," << q.y() << "," << q.z() << "," << q.w();
        } else {
            log << ",,,,,,,";
        }
        js << "}";
        udp.send(js.str());
        log << "\n";

        if (map && std::chrono::duration<double>(b - tpts).count() > 2.0) {   // the sparse map for the map view
            tpts = b;
            std::vector<ORB_SLAM3::MapPoint *> all = map->GetAllMapPoints();
            const size_t stride = all.size() > 4000 ? all.size() / 4000 + 1 : 1;
            std::ostringstream ps;
            ps << std::fixed << std::setprecision(3);
            int n = 0;
            auto flush = [&](bool last) {
                udp.send("{\"points\":[" + ps.str() + "],\"last\":" + (last ? "1" : "0") + ",\"map\":" +
                         std::to_string(map->GetId()) + "}");
                ps.str(""); n = 0;
            };
            udp.send("{\"points_begin\":1}");
            for (size_t i = 0; i < all.size(); i += stride) {
                if (!all[i] || all[i]->isBad()) continue;
                const Eigen::Vector3f X = all[i]->GetWorldPos();
                ps << (n ? "," : "") << "[" << X.x() << "," << X.y() << "," << X.z() << "]";
                if (++n == 500) flush(false);
            }
            flush(true);
        }

        sum_ms += ms;
        frames++;
        if (st != last_state) { std::cout << "[" << std::setprecision(1) << t << " s] state " << st << std::endl; last_state = st; }
        if (std::chrono::duration<double>(b - tlog).count() > 10.0) {
            std::cout << "  " << std::setprecision(1) << frames / std::chrono::duration<double>(b - tlog).count()
                      << " fps, tracking " << sum_ms / frames << " ms/frame, " << nkf << " keyframes, " << nmp
                      << " map points" << std::endl;
            frames = 0; sum_ms = 0; tlog = b;
        }
    }
    log.close();
    SLAM.Shutdown();
    SLAM.SaveTrajectoryEuRoC(out + "/CameraTrajectory_euroc.txt");
    SLAM.SaveKeyFrameTrajectoryTUM(out + "/KeyFrameTrajectory.txt");
    if (last_map) {
        std::ofstream mpf(out + "/mappoints.txt");
        mpf << std::fixed << std::setprecision(4);
        for (auto *mp : last_map->GetAllMapPoints())
            if (mp && !mp->isBad()) { const Eigen::Vector3f X = mp->GetWorldPos(); mpf << X.x() << " " << X.y() << " " << X.z() << "\n"; }
    }
    std::cout << "saved to " << out << std::endl;
    return 0;
}
