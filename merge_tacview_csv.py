import os
import pandas as pd

def merge_csv_to_acmi():
    tacview_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_output", "tacview")
    output_file = os.path.join(tacview_dir, "merged_flight.acmi")
    
    if not os.path.exists(tacview_dir):
        print(f"Error: {tacview_dir} does not exist.")
        return

    csv_files = [f for f in os.listdir(tacview_dir) if f.endswith(".csv")]
    if not csv_files:
        print("No CSV files found in tacview directory.")
        return

    print(f"Found {len(csv_files)} telemetry files. Merging...")

    # Use encoding='utf-8' WITHOUT BOM, and newline='\n' for Unix endings
    with open(output_file, "w", encoding="utf-8", newline='\n') as acmi:
        # Header - must be exactly the first line
        acmi.write("FileType=text/acmi/tacview\n")
        acmi.write("FileVersion=2.1\n")
        acmi.write("0,ReferenceTime=2024-01-01T00:00:00Z\n")
        acmi.write("0,Title=BVR Gym Flight\n")

        # In ACMI, we should group by time if possible, or just list objects.
        # However, many exporters simply list object properties under time headers.
        
        objects_to_process = []
        for csv_file in csv_files:
            file_path = os.path.join(tacview_dir, csv_file)
            if os.path.getsize(file_path) < 100:
                continue
            if csv_file == "merged_flight.acmi":
                continue
                
            try:
                df = pd.read_csv(file_path)
                if not df.empty:
                    name = csv_file.replace(".csv", "")
                    color = "Blue" if "[Blue]" in csv_file else "Red"
                    objects_to_process.append({
                        "df": df,
                        "name": name,
                        "color": color
                    })
            except:
                continue

        # Create objects with unique hex IDs
        for i, obj in enumerate(objects_to_process):
            obj_id = hex(i + 1)[2:] # Simply 1, 2, 3... in hex
            obj["id"] = obj_id
            
            # Determine object type
            if "F-16" in obj['name']:
                obj_type = "Air+FixedWing"
            elif "AIM" in obj['name']:
                obj_type = "Weapon+Missile"
            else:
                obj_type = "Air+FixedWing"
            
            # Simplified property line
            acmi.write(f"{obj_id},Name={obj['name']},Color={obj['color']},Type={obj_type}\n")

        # Write telemetry data
        # To be safe, we'll sort all data points by time to avoid skips
        all_points = []
        for obj in objects_to_process:
            for _, row in obj["df"].iterrows():
                all_points.append({
                    "time": row['Time'],
                    "id": obj["id"],
                    "lon": row['Longitude'],
                    "lat": row['Latitude'],
                    "alt": row['Altitude'],
                    "roll": row['Roll (deg)'],
                    "pitch": row['Pitch (deg)'],
                    "yaw": row['Yaw (deg)']
                })
        
        all_points.sort(key=lambda x: x["time"])

        current_time = -1
        for p in all_points:
            if abs(p["time"] - current_time) > 0.001:
                current_time = p["time"]
                acmi.write(f"#{current_time:.2f}\n")
            
            # Tacview Telemetry: T=Lon|Lat|Alt|Roll|Pitch|Yaw
            # Use format to avoid scientific notation
            acmi.write(f"{p['id']},T={p['lon']:.7f}|{p['lat']:.7f}|{p['alt']:.2f}|{p['roll']:.2f}|{p['pitch']:.2f}|{p['yaw']:.2f}\n")

    print(f"Successfully created: {output_file}")

if __name__ == "__main__":
    merge_csv_to_acmi()
