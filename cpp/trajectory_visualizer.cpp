/*
Enhanced Fish Trajectory Visualizer with Dual Camera Windows
Added Best/Worst RMSE navigation with 'B' and 'W' keys

This C++ program provides separate GUI windows for left and right camera coordinates
with strict RMSE analysis and enhanced visual features.

Requires: OpenCV for GUI and visualization
Compile with: make
*/

#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <map>
#include <string>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <random>
#include <chrono>

const double EXCELLENT_RMSE_THRESHOLD = 1;
const double ACCEPTABLE_RMSE_THRESHOLD = 3;


struct TrajectoryPoint {
    int id;
    int frame;
    double x_left, y_left, x_right, y_right;
};

struct TrajectoryRMSEInfo {
    int trajectory_id;
    double rmse_score;
    int point_count;
    std::string quality;
};

struct RMSESummary {
    std::vector<int> common_ids;
    std::vector<TrajectoryRMSEInfo> rankings;
    double average_rmse = 0.0;
    int total_trajectories = 0;
    int total_points = 0;
    int excellent_count = 0;
    int acceptable_count = 0;
    int bad_count = 0;
};


class TrajectoryData {
public:
    std::map<int, std::vector<TrajectoryPoint>> trajectories;
    
    void loadFromCSV(const std::string& filename) {
        std::ifstream file(filename);
        std::string line;
        
        if (!file.is_open()) {
            std::cerr << "Error: Cannot open file " << filename << std::endl;
            return;
        }
        
        // Skip header
        std::getline(file, line);
        
        while (std::getline(file, line)) {
            std::stringstream ss(line);
            std::string cell;
            
            TrajectoryPoint point;
            
            std::getline(ss, cell, ',');
            point.id = std::stoi(cell);
            
            std::getline(ss, cell, ',');
            point.frame = std::stoi(cell);
            
            std::getline(ss, cell, ',');
            point.x_left = std::stod(cell);
            
            std::getline(ss, cell, ',');
            point.y_left = std::stod(cell);
            
            std::getline(ss, cell, ',');
            point.x_right = std::stod(cell);
            
            std::getline(ss, cell, ',');
            point.y_right = std::stod(cell);
            
            trajectories[point.id].push_back(point);
        }
        
        // Sort each trajectory by frame (for safety)
        for (auto& [id, traj] : trajectories) {
            std::sort(traj.begin(), traj.end(), 
                     [](const TrajectoryPoint& a, const TrajectoryPoint& b) {
                         return a.frame < b.frame;
                     });
        }
    }
};

class RMSECalculator {
public:
    struct RMSEResult {
        double x_left_rmse, y_left_rmse, x_right_rmse, y_right_rmse;
        double total_rmse;
        int point_count;
    };
    
    static double calculateRMSE(const std::vector<double>& actual, 
                               const std::vector<double>& predicted) {
        if (actual.size() != predicted.size() || actual.empty()) {
            return 0.0;
        }
        
        double sum_squared_error = 0.0;
        for (size_t i = 0; i < actual.size(); ++i) {
            double error = actual[i] - predicted[i];
            sum_squared_error += error * error;
        }
        
        return std::sqrt(sum_squared_error / actual.size());
    }
    
    static RMSEResult calculateTrajectoryRMSE(const std::vector<TrajectoryPoint>& actual,
                                            const std::vector<TrajectoryPoint>& predicted) {
        RMSEResult result = {0, 0, 0, 0, 0, 0};
        
        std::vector<double> actual_x_left, actual_y_left, actual_x_right, actual_y_right;
        std::vector<double> pred_x_left, pred_y_left, pred_x_right, pred_y_right;
        
        // Match frames between actual and predicted
        for (const auto& pred_point : predicted) {
            auto it = std::find_if(actual.begin(), actual.end(),
                                 [&](const TrajectoryPoint& p) { 
                                     return p.frame == pred_point.frame; 
                                 });
            
            if (it != actual.end()) {
                actual_x_left.push_back(it->x_left);
                actual_y_left.push_back(it->y_left);
                actual_x_right.push_back(it->x_right);
                actual_y_right.push_back(it->y_right);
                
                pred_x_left.push_back(pred_point.x_left);
                pred_y_left.push_back(pred_point.y_left);
                pred_x_right.push_back(pred_point.x_right);
                pred_y_right.push_back(pred_point.y_right);
            }
        }
        
        if (!actual_x_left.empty()) {
            result.x_left_rmse = calculateRMSE(actual_x_left, pred_x_left);
            result.y_left_rmse = calculateRMSE(actual_y_left, pred_y_left);
            result.x_right_rmse = calculateRMSE(actual_x_right, pred_x_right);
            result.y_right_rmse = calculateRMSE(actual_y_right, pred_y_right);
            
            result.total_rmse = (result.x_left_rmse + result.y_left_rmse + 
                               result.x_right_rmse + result.y_right_rmse) / 4.0;
            result.point_count = actual_x_left.size();
        }
        
        return result;
    }
};

RMSESummary analyzeRMSE(const TrajectoryData& actual_data, const TrajectoryData& predicted_data) {
    RMSESummary summary;

    std::cout << "\n=== STRICT RMSE ANALYSIS (>15 = BAD) ===" << std::endl;
    std::cout << std::fixed << std::setprecision(2);

    // Determine IDs present in both
    for (const auto& [id, actual_traj] : actual_data.trajectories) {
        if (predicted_data.trajectories.find(id) != predicted_data.trajectories.end()) {
            summary.common_ids.push_back(id);
        }
    }

    std::cout << "Found " << summary.common_ids.size() << " common trajectory IDs" << std::endl;
    std::cout << "\nTrajectory ID | Points | Total RMSE | Quality" << std::endl;
    std::cout << "-------------|--------|-----------|--------" << std::endl;

    for (int id : summary.common_ids) {
        const auto& actual_traj = actual_data.trajectories.at(id);
        const auto& pred_traj   = predicted_data.trajectories.at(id);

        auto rmse = RMSECalculator::calculateTrajectoryRMSE(actual_traj, pred_traj);

        std::string quality;
        if (rmse.total_rmse < EXCELLENT_RMSE_THRESHOLD) {
            quality = "EXCELLENT";
            summary.excellent_count++;
        } else if (rmse.total_rmse < ACCEPTABLE_RMSE_THRESHOLD) {
            quality = "ACCEPTABLE";
            summary.acceptable_count++;
        } else {
            quality = "BAD";
            summary.bad_count++;
        }

        if (rmse.point_count > 0) {
            summary.average_rmse += rmse.total_rmse; // accumulate
            summary.total_trajectories++;
            summary.total_points += rmse.point_count;

            TrajectoryRMSEInfo info;
            info.trajectory_id = id;
            info.rmse_score    = rmse.total_rmse;
            info.point_count   = rmse.point_count;
            info.quality       = quality;
            summary.rankings.push_back(info);

            std::cout << std::setw(12) << id << " | "
                      << std::setw(6)  << rmse.point_count << " | "
                      << std::setw(9)  << rmse.total_rmse << " | "
                      << quality << std::endl;
        }
    }

    if (summary.total_trajectories > 0) {
        summary.average_rmse /= summary.total_trajectories;
    } else {
        summary.average_rmse = 0.0;
    }

    std::cout << "\n=== SUMMARY ===" << std::endl;
    std::cout << "Total trajectories analyzed: " << summary.total_trajectories << std::endl;
    std::cout << "Total prediction points: "      << summary.total_points << std::endl;
    std::cout << "Average RMSE across all trajectories: " << summary.average_rmse << std::endl;
    std::cout << "\n=== QUALITY BREAKDOWN ===" << std::endl;
    std::cout << "Excellent (RMSE < 5): "   << summary.excellent_count
              << " (" << (summary.total_trajectories ? 100.0 * summary.excellent_count / summary.total_trajectories : 0) << "%)" << std::endl;
    std::cout << "Acceptable (RMSE 5-15): " << summary.acceptable_count
              << " (" << (summary.total_trajectories ? 100.0 * summary.acceptable_count / summary.total_trajectories : 0) << "%)" << std::endl;
    std::cout << "Bad (RMSE > 15): "        << summary.bad_count
              << " (" << (summary.total_trajectories ? 100.0 * summary.bad_count / summary.total_trajectories : 0) << "%)" << std::endl;

    return summary;
}

class DualCameraVisualizer {
private:
    cv::Mat combined_canvas;
    int canvas_width = 1600;
    int canvas_height = 700;
    int current_trajectory = 0;
    std::vector<int> trajectory_ids;
    int margin = 80;
    int plot_width;
    int plot_height;
    int info_panel_height = 100;
    std::mt19937 rng;
    double overall_average_rmse = 0.0;
    int total_trajectories_count = 0;
    
    // NEW: Store RMSE information for best/worst navigation
    std::vector<TrajectoryRMSEInfo> rmse_rankings;
    int best_rmse_trajectory_id = -1;
    int worst_rmse_trajectory_id = -1;
    
public:
    DualCameraVisualizer() {
        combined_canvas = cv::Mat::zeros(canvas_height, canvas_width, CV_8UC3);
        plot_width = (canvas_width - 3 * margin) / 2; // Divide width for two plots
        plot_height = canvas_height - 2 * margin - info_panel_height;
        
        // Initialize random number generator with current time
        rng.seed(std::chrono::steady_clock::now().time_since_epoch().count());
    }
    
    void setTrajectoryIds(const std::vector<int>& ids) {
        trajectory_ids = ids;
    }
    
    void setOverallStats(double avg_rmse, int total_count) {
        overall_average_rmse = avg_rmse;
        total_trajectories_count = total_count;
    }
    
    // NEW: Set RMSE rankings for best/worst navigation
    void setRMSERankings(const std::vector<TrajectoryRMSEInfo>& rankings) {
        rmse_rankings = rankings;
        
        if (!rmse_rankings.empty()) {
            // Find best and worst RMSE trajectories
            auto best_it = std::min_element(rmse_rankings.begin(), rmse_rankings.end(),
                [](const TrajectoryRMSEInfo& a, const TrajectoryRMSEInfo& b) {
                    return a.rmse_score < b.rmse_score;
                });
            
            auto worst_it = std::max_element(rmse_rankings.begin(), rmse_rankings.end(),
                [](const TrajectoryRMSEInfo& a, const TrajectoryRMSEInfo& b) {
                    return a.rmse_score < b.rmse_score;
                });
            
            best_rmse_trajectory_id = best_it->trajectory_id;
            worst_rmse_trajectory_id = worst_it->trajectory_id;
            
            std::cout << "\nBest RMSE: ID " << best_rmse_trajectory_id 
                      << " (RMSE: " << std::fixed << std::setprecision(2) 
                      << best_it->rmse_score << ")" << std::endl;
            std::cout << "Worst RMSE: ID " << worst_rmse_trajectory_id 
                      << " (RMSE: " << worst_it->rmse_score << ")" << std::endl;
        }
    }
    
    // NEW: Jump to specific trajectory by ID
    void jumpToTrajectoryId(int target_id) {
        auto it = std::find(trajectory_ids.begin(), trajectory_ids.end(), target_id);
        if (it != trajectory_ids.end()) {
            current_trajectory = std::distance(trajectory_ids.begin(), it);
            std::cout << "Jumped to trajectory ID " << target_id 
                      << " (index " << current_trajectory << ")" << std::endl;
        } else {
            std::cout << "Trajectory ID " << target_id << " not found!" << std::endl;
        }
    }
    
    cv::Point2f scalePoint(double x, double y, double min_x, double max_x, 
                          double min_y, double max_y, bool is_left_camera) {
        if (max_x == min_x || max_y == min_y) {
            int plot_x_offset = is_left_camera ? margin : (margin + plot_width + margin);
            return cv::Point2f(plot_x_offset + plot_width/2, margin + plot_height/2);
        }
        
        int plot_x_offset = is_left_camera ? margin : (margin + plot_width + margin);
        float scaled_x = plot_x_offset + (x - min_x) / (max_x - min_x) * plot_width;
        float scaled_y = margin + (1.0 - (y - min_y) / (max_y - min_y)) * plot_height;
        return cv::Point2f(scaled_x, scaled_y);
    }
    
    void drawGrid(cv::Mat& canvas, double min_x, double max_x, double min_y, double max_y, const std::string& title, bool is_left_camera) {
        // Calculate plot position
        int plot_x_offset = is_left_camera ? margin : (margin + plot_width + margin);
        
        // Dark background for plot area
        cv::Scalar plot_bg(20, 20, 20);
        cv::rectangle(canvas, cv::Point(plot_x_offset, margin), 
                     cv::Point(plot_x_offset + plot_width, margin + plot_height), plot_bg, -1);
        
        // Add camera title
        cv::putText(canvas, title + " Camera", cv::Point(plot_x_offset + plot_width/2 - 60, 30),
                   cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2);
        
        // Draw grid lines
        cv::Scalar grid_color(60, 60, 60);
        
        // Vertical grid lines
        for (int i = 1; i < 10; ++i) {
            int x = plot_x_offset + (i * plot_width) / 10;
            cv::line(canvas, cv::Point(x, margin), cv::Point(x, margin + plot_height), grid_color, 1);
        }
        
        // Horizontal grid lines
        for (int i = 1; i < 8; ++i) {
            int y = margin + (i * plot_height) / 8;
            cv::line(canvas, cv::Point(plot_x_offset, y), cv::Point(plot_x_offset + plot_width, y), grid_color, 1);
        }
        
        // Draw main axes
        cv::Scalar axis_color(150, 150, 150);
        cv::rectangle(canvas, cv::Point(plot_x_offset, margin), 
                     cv::Point(plot_x_offset + plot_width, margin + plot_height), axis_color, 2);
        
        // Add coordinate range labels
        cv::putText(canvas, std::to_string((int)min_x), cv::Point(plot_x_offset, margin + plot_height + 20),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
        cv::putText(canvas, std::to_string((int)max_x), cv::Point(plot_x_offset + plot_width - 40, margin + plot_height + 20),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
        cv::putText(canvas, std::to_string((int)max_y), cv::Point(plot_x_offset - 50, margin + 10),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
        cv::putText(canvas, std::to_string((int)min_y), cv::Point(plot_x_offset - 50, margin + plot_height),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
    }
    
    void drawInfoPanel(cv::Mat& canvas, int trajectory_id, const RMSECalculator::RMSEResult& rmse, 
                      int total_trajectories, int current_index) {
        // Info panel background - spans full width
        cv::Scalar panel_bg(40, 40, 60);
        int panel_y = margin + plot_height + 50;
        cv::rectangle(canvas, cv::Point(margin, panel_y), 
                     cv::Point(canvas_width - margin, canvas_height - 20), panel_bg, -1);
        
        // Add border
        cv::rectangle(canvas, cv::Point(margin, panel_y), 
                     cv::Point(canvas_width - margin, canvas_height - 20), 
                     cv::Scalar(100, 100, 100), 2);
        
        // Title with special indicators for best/worst
        cv::Scalar title_color(100, 255, 255);
        std::string title = "ID: " + std::to_string(trajectory_id) + 
                          " (" + std::to_string(current_index + 1) + "/" + std::to_string(total_trajectories) + ")";
        
        // NEW: Add special indicators for best/worst RMSE
        if (trajectory_id == best_rmse_trajectory_id) {
            title += " ★ BEST RMSE";
            title_color = cv::Scalar(100, 255, 100); // Green for best
        } else if (trajectory_id == worst_rmse_trajectory_id) {
            title += " ✗ WORST RMSE";
            title_color = cv::Scalar(100, 100, 255); // Red for worst
        }
        
        cv::putText(canvas, title, cv::Point(margin + 20, panel_y + 20), 
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, title_color, 2);
        
        // Points count and current RMSE
        cv::putText(canvas, "Points: " + std::to_string(rmse.point_count), 
                   cv::Point(margin + 20, panel_y + 40), cv::FONT_HERSHEY_SIMPLEX, 0.5, 
                   cv::Scalar(255, 255, 255), 1);
        
        // Total RMSE with strict color coding
        std::ostringstream rmse_stream;
        rmse_stream << std::fixed << std::setprecision(1);
        
        cv::Scalar good_color(100, 255, 100);    // Green for good RMSE (< 5)
        cv::Scalar warn_color(100, 255, 255);    // Yellow for acceptable RMSE (5-15)
        cv::Scalar bad_color(100, 100, 255);     // Red for bad RMSE (> 15)
        
        cv::Scalar total_color = rmse.total_rmse < EXCELLENT_RMSE_THRESHOLD ? good_color : (rmse.total_rmse < ACCEPTABLE_RMSE_THRESHOLD ? warn_color : bad_color);
        rmse_stream << "Current RMSE: " << rmse.total_rmse;
        cv::putText(canvas, rmse_stream.str(), cv::Point(margin + 400, panel_y + 40), 
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, total_color, 2);
        
        // Overall average RMSE box
        cv::Scalar avg_color = overall_average_rmse < 5 ? good_color : (overall_average_rmse < 15 ? warn_color : bad_color);
        rmse_stream.str("");
        rmse_stream << "Overall Avg RMSE: " << overall_average_rmse;
        cv::putText(canvas, rmse_stream.str(), cv::Point(margin + 20, panel_y + 60), 
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, avg_color, 2);
        
        // Quality indicator for current trajectory
        std::string quality;
        cv::Scalar quality_color;
        if (rmse.total_rmse < EXCELLENT_RMSE_THRESHOLD) {
            quality = "EXCELLENT";
            quality_color = good_color;
        } else if (rmse.total_rmse < ACCEPTABLE_RMSE_THRESHOLD) {
            quality = "ACCEPTABLE";
            quality_color = warn_color;
        } else {
            quality = "BAD";
            quality_color = bad_color;
        }
        
        cv::putText(canvas, quality, cv::Point(margin + 800, panel_y + 40), 
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, quality_color, 2);
    }
    
    void drawLegend(cv::Mat& canvas, bool is_left_camera) {
        int plot_x_offset = is_left_camera ? margin : (margin + plot_width + margin);
        int legend_x = plot_x_offset + plot_width - 200;    // narrower
        int legend_y = margin + 20;

        int line_length = 25;
        int padding = 8;
        int row_height = 20;
        int rows = 2; // Actual + Predicted
        int box_width = 180;
        int box_height = padding * 2 + rows * row_height + 6;

        // Background (shrunk)
        cv::Scalar legend_bg(40, 40, 40);
        cv::rectangle(canvas,
                      cv::Point(legend_x - padding, legend_y - padding),
                      cv::Point(legend_x - padding + box_width, legend_y - padding + box_height),
                      legend_bg, -1);
        cv::rectangle(canvas,
                      cv::Point(legend_x - padding, legend_y - padding),
                      cv::Point(legend_x - padding + box_width, legend_y - padding + box_height),
                      cv::Scalar(100,100,100), 1);

        int item_y = legend_y + 5;
        std::string camera_type = is_left_camera ? "Left" : "Right";

        // Actual
        cv::line(canvas,
                 cv::Point(legend_x, item_y),
                 cv::Point(legend_x + line_length, item_y),
                 cv::Scalar(255,150,100), 3);
        cv::putText(canvas, "Actual " + camera_type,
                    cv::Point(legend_x + line_length + 10, item_y + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(230,230,230), 1);

        // Predicted
        item_y += row_height;
        cv::line(canvas,
                 cv::Point(legend_x, item_y),
                 cv::Point(legend_x + line_length, item_y),
                 cv::Scalar(100,100,255), 3);
        cv::putText(canvas, "Predicted " + camera_type,
                    cv::Point(legend_x + line_length + 10, item_y + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(230,230,230), 1);
    }

    
    void drawTrajectoryPoints(cv::Mat& canvas, const std::vector<TrajectoryPoint>& trajectory, 
                             cv::Scalar color, bool is_left_camera,
                             double min_x, double max_x, double min_y, double max_y,
                             bool draw_points = true, bool draw_frame_numbers = false) {
        
        // Draw trajectory lines for specific camera
        for (size_t i = 1; i < trajectory.size(); ++i) {
            cv::Point2f prev_pt, curr_pt;
            
            if (is_left_camera) {
                prev_pt = scalePoint(trajectory[i-1].x_left, trajectory[i-1].y_left, min_x, max_x, min_y, max_y, true);
                curr_pt = scalePoint(trajectory[i].x_left, trajectory[i].y_left, min_x, max_x, min_y, max_y, true);
            } else {
                prev_pt = scalePoint(trajectory[i-1].x_right, trajectory[i-1].y_right, min_x, max_x, min_y, max_y, false);
                curr_pt = scalePoint(trajectory[i].x_right, trajectory[i].y_right, min_x, max_x, min_y, max_y, false);
            }
            
            cv::line(canvas, prev_pt, curr_pt, color, 3);
        }
        
        // Draw points as circles for specific camera
        if (draw_points) {
            for (const auto& point : trajectory) {
                cv::Point2f pt;
                
                if (is_left_camera) {
                    pt = scalePoint(point.x_left, point.y_left, min_x, max_x, min_y, max_y, true);
                } else {
                    pt = scalePoint(point.x_right, point.y_right, min_x, max_x, min_y, max_y, false);
                }
                
                cv::circle(canvas, pt, 4, color, -1);
                cv::circle(canvas, pt, 5, cv::Scalar(255, 255, 255), 1);
                
                // Frame numbers
                if (draw_frame_numbers && point.frame % 3 == 0) {
                    cv::putText(canvas, std::to_string(point.frame), 
                               cv::Point(pt.x + 8, pt.y - 8),
                               cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
                }
            }
        }
    }
    
    void visualizeTrajectory(const TrajectoryData& actual_data,
                           const TrajectoryData& predicted_data,
                           int trajectory_id) {
        // Clear combined canvas
        combined_canvas = cv::Mat::zeros(canvas_height, canvas_width, CV_8UC3);
        
        if (actual_data.trajectories.find(trajectory_id) == actual_data.trajectories.end()) {
            cv::putText(combined_canvas, "Trajectory not found", cv::Point(canvas_width/2 - 100, canvas_height/2),
                       cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 0, 255), 2);
            return;
        }
        
        const auto& actual_traj = actual_data.trajectories.at(trajectory_id);
        
        // Calculate separate bounds for left and right cameras
        double min_x_left = 1e9, max_x_left = -1e9, min_y_left = 1e9, max_y_left = -1e9;
        double min_x_right = 1e9, max_x_right = -1e9, min_y_right = 1e9, max_y_right = -1e9;
        
        // Get bounds from actual trajectory - separate for each camera
        for (const auto& point : actual_traj) {
            min_x_left = std::min(min_x_left, point.x_left);
            max_x_left = std::max(max_x_left, point.x_left);
            min_y_left = std::min(min_y_left, point.y_left);
            max_y_left = std::max(max_y_left, point.y_left);
            
            min_x_right = std::min(min_x_right, point.x_right);
            max_x_right = std::max(max_x_right, point.x_right);
            min_y_right = std::min(min_y_right, point.y_right);
            max_y_right = std::max(max_y_right, point.y_right);
        }
        
        // Include predicted trajectory in bounds
        if (predicted_data.trajectories.find(trajectory_id) != predicted_data.trajectories.end()) {
            const auto& pred_traj = predicted_data.trajectories.at(trajectory_id);
            for (const auto& point : pred_traj) {
                min_x_left = std::min(min_x_left, point.x_left);
                max_x_left = std::max(max_x_left, point.x_left);
                min_y_left = std::min(min_y_left, point.y_left);
                max_y_left = std::max(max_y_left, point.y_left);
                
                min_x_right = std::min(min_x_right, point.x_right);
                max_x_right = std::max(max_x_right, point.x_right);
                min_y_right = std::min(min_y_right, point.y_right);
                max_y_right = std::max(max_y_right, point.y_right);
            }
        }
        
        // Add padding
        double padding_x_left = std::max(20.0, (max_x_left - min_x_left) * 0.1);
        double padding_y_left = std::max(20.0, (max_y_left - min_y_left) * 0.1);
        min_x_left -= padding_x_left; max_x_left += padding_x_left;
        min_y_left -= padding_y_left; max_y_left += padding_y_left;
        
        double padding_x_right = std::max(20.0, (max_x_right - min_x_right) * 0.1);
        double padding_y_right = std::max(20.0, (max_y_right - min_y_right) * 0.1);
        min_x_right -= padding_x_right; max_x_right += padding_x_right;
        min_y_right -= padding_y_right; max_y_right += padding_y_right;
        
        // Draw grids for both cameras on single canvas
        drawGrid(combined_canvas, min_x_left, max_x_left, min_y_left, max_y_left, "Left", true);
        drawGrid(combined_canvas, min_x_right, max_x_right, min_y_right, max_y_right, "Right", false);
        
        // Draw actual trajectories (blue-ish color)
        drawTrajectoryPoints(combined_canvas, actual_traj, cv::Scalar(255, 150, 100), true,
                           min_x_left, max_x_left, min_y_left, max_y_left, true, true);
        drawTrajectoryPoints(combined_canvas, actual_traj, cv::Scalar(255, 150, 100), false,
                           min_x_right, max_x_right, min_y_right, max_y_right, true, true);
        
        // Draw predicted trajectories if available (red color)
        RMSECalculator::RMSEResult rmse = {0, 0, 0, 0, 0, 0};
        if (predicted_data.trajectories.find(trajectory_id) != predicted_data.trajectories.end()) {
            const auto& pred_traj = predicted_data.trajectories.at(trajectory_id);
            
            drawTrajectoryPoints(combined_canvas, pred_traj, cv::Scalar(100, 100, 255), true,
                               min_x_left, max_x_left, min_y_left, max_y_left, true, true);
            drawTrajectoryPoints(combined_canvas, pred_traj, cv::Scalar(100, 100, 255), false,
                               min_x_right, max_x_right, min_y_right, max_y_right, true, true);
            
            // Calculate RMSE
            rmse = RMSECalculator::calculateTrajectoryRMSE(actual_traj, pred_traj);
        }
        
        // Draw legends
        drawLegend(combined_canvas, true);
        drawLegend(combined_canvas, false);
        
        // Draw info panel (single panel for combined view)
        drawInfoPanel(combined_canvas, trajectory_id, rmse, trajectory_ids.size(), current_trajectory);
        
        // Updated controls information with new B/W keys
        cv::putText(combined_canvas, "Controls: [N]ext | [P]revious | [R]andom | [B]est RMSE | [W]orst RMSE | [Q]uit | [SPACE] Pause", 
                   cv::Point(margin, canvas_height - 5),
                   cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
    }
    
    void show() {
        cv::imshow("Fish Trajectory - Dual Camera View", combined_canvas);
        
        // Position window
        cv::moveWindow("Fish Trajectory - Dual Camera View", 100, 100);
    }
    
    int handleInput() {
        int key = cv::waitKey(30) & 0xFF;
        
        if (key == 'n' || key == 'N') {
            current_trajectory = (current_trajectory + 1) % trajectory_ids.size();
            return 1; // Next
        } else if (key == 'p' || key == 'P') {
            current_trajectory = (current_trajectory - 1 + trajectory_ids.size()) % trajectory_ids.size();
            return -1; // Previous
        } else if (key == 'r' || key == 'R') {
            // Random trajectory selection
            std::uniform_int_distribution<int> dist(0, trajectory_ids.size() - 1);
            current_trajectory = dist(rng);
            return 3; // Random
        } else if (key == 'b' || key == 'B') {
            // NEW: Jump to best RMSE trajectory
            if (best_rmse_trajectory_id != -1) {
                jumpToTrajectoryId(best_rmse_trajectory_id);
                std::cout << "Showing BEST RMSE trajectory" << std::endl;
            } else {
                std::cout << "Best RMSE trajectory not available" << std::endl;
            }
            return 4; // Best
        } else if (key == 'w' || key == 'W') {
            // NEW: Jump to worst RMSE trajectory
            if (worst_rmse_trajectory_id != -1) {
                jumpToTrajectoryId(worst_rmse_trajectory_id);
                std::cout << "Showing WORST RMSE trajectory" << std::endl;
            } else {
                std::cout << "Worst RMSE trajectory not available" << std::endl;
            }
            return 5; // Worst
        } else if (key == 'q' || key == 'Q' || key == 27) { // ESC
            return 0; // Quit
        } else if (key == 32) { // SPACE
            cv::waitKey(0); // Pause until any key
            return 2;
        }
        
        return 2; // Continue
    }
    
    int getCurrentTrajectoryId() {
        if (current_trajectory < (int)trajectory_ids.size()) {
            return trajectory_ids[current_trajectory];
        }
        return -1;
    }
};

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cout << "Usage: " << argv[0] << " <actual_trajectory_file.csv> <predicted_trajectory_file.csv>" << std::endl;
        return -1;
    }
    
    std::string actual_file = argv[1];
    std::string predicted_file = argv[2];
    
    // Load data
    TrajectoryData actual_data, predicted_data;
    
    std::cout << "Loading actual trajectory data from: " << actual_file << std::endl;
    actual_data.loadFromCSV(actual_file);
    
    std::cout << "Loading predicted trajectory data from: " << predicted_file << std::endl;
    predicted_data.loadFromCSV(predicted_file);
    
    // Calculate RMSE for each trajectory
    RMSESummary summary = analyzeRMSE(actual_data, predicted_data);

    // Dual Camera Visualization
    std::cout << "\nStarting dual camera trajectory visualization..." << std::endl;
    std::cout << "Two separate windows: Left Camera and Right Camera coordinates" << std::endl;
    std::cout << "Controls: 'N' = next | 'P' = previous | 'R' = random | 'B' = best RMSE | 'W' = worst RMSE | 'Q' = quit | 'SPACE' = pause" << std::endl;
    
    DualCameraVisualizer visualizer;
    visualizer.setTrajectoryIds(summary.common_ids);
    visualizer.setOverallStats(summary.average_rmse, summary.total_trajectories);
    visualizer.setRMSERankings(summary.rankings);

    int action = 2;
    while (action != 0) {
        int current_id = visualizer.getCurrentTrajectoryId();
        if (current_id == -1) break;
        
        visualizer.visualizeTrajectory(actual_data, predicted_data, current_id);
        visualizer.show();
        
        action = visualizer.handleInput();
    }
    
    cv::destroyAllWindows();
    std::cout << "Visualization completed." << std::endl;
    return 0;
}