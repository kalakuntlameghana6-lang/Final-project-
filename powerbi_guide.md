# Power BI Dashboard Guide

1. Open Power BI Desktop and choose **Get data → Text/CSV**.
2. Import `data/appointments.csv`.
3. In Power Query, confirm data types: age and numeric counts as whole numbers; no_show as whole number; remaining fields as text.
4. Create a measure:

   ```DAX
   Total Appointments = COUNTROWS(appointments)
   ```

5. Create a measure:

   ```DAX
   No Shows = SUM(appointments[no_show])
   ```

6. Create a measure:

   ```DAX
   No-Show Rate = DIVIDE([No Shows], [Total Appointments], 0)
   ```

7. Suggested visuals:
   - Card: Total Appointments
   - Card: No Shows
   - Card: No-Show Rate
   - Clustered column chart: weekday vs appointment count
   - Column chart: SMS received vs average no_show
   - Bar chart: age group vs no-show count (create age groups in Power Query or DAX)
   - Slicers: weekday, SMS received, scholarship
8. Add a note to the dashboard: **Synthetic learning dataset; not real patient data.**
